"""Cached real-time PyTorch LSTM predictor for movement + 20-coin & 8-drone interception."""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .model import EchoMovementLSTM
from .preprocessing import (
    DRONE_NAMES,
    MAP_HALF_EXTENT,
    MOVEMENT_CLASSES,
    NUM_CLASSES,
    NUM_COINS,
    NUM_FEATURES,
    SEQUENCE_LENGTH,
    coin_info_dict,
    records_to_feature_matrix,
)
from .train import DEFAULT_MODELS_DIR, get_latest_model_path


class MovementPredictor:
    """Thread-safe inference wrapper that caches loaded PyTorch LSTM weights."""

    def __init__(self, models_dir: Optional[str] = None) -> None:
        self.models_dir = models_dir or DEFAULT_MODELS_DIR
        self._lock = threading.RLock()
        self._model: Optional[EchoMovementLSTM] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._seq_length: int = SEQUENCE_LENGTH
        self._model_version: int = 0
        self._created_at: Optional[str] = None
        self._drone_assignments: List[Dict[str, Any]] = []
        self._visited_route: List[int] = []
        self.reload()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> int:
        return self._model_version

    def reload(self) -> bool:
        path = get_latest_model_path(self.models_dir)
        with self._lock:
            if not os.path.exists(path):
                self._model = None
                self._mean = None
                self._std = None
                self._model_version = 0
                self._created_at = None
                self._drone_assignments = []
                self._visited_route = []
                return False

            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                cfg = ckpt.get("config", {})
                if int(cfg.get("input_size", 0)) != NUM_FEATURES or int(cfg.get("num_coins", 0)) != NUM_COINS:
                    self.clear()
                    return False
                model = EchoMovementLSTM(
                    input_size=int(cfg["input_size"]),
                    hidden_size=int(cfg["hidden_size"]),
                    num_layers=int(cfg["num_layers"]),
                    num_classes=int(cfg["num_classes"]),
                    num_coins=int(cfg.get("num_coins", NUM_COINS)),
                    dropout=float(cfg.get("dropout", 0.2)),
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
            except Exception:
                self.clear()
                return False

            self._model = model
            self._mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
            self._std = np.array(ckpt["scaler_std"], dtype=np.float32)
            self._std = np.where(self._std < 1e-5, 1.0, self._std).astype(np.float32)
            self._seq_length = int(ckpt.get("sequence_length", SEQUENCE_LENGTH))
            self._model_version = int(ckpt.get("model_version", 1))
            self._created_at = ckpt.get("created_at")
            self._drone_assignments = list(ckpt.get("drone_assignments", []))
            self._visited_route = list(ckpt.get("visited_coin_route", []))
            return True

    def clear(self) -> None:
        with self._lock:
            self._model = None
            self._mean = None
            self._std = None
            self._model_version = 0
            self._created_at = None
            self._drone_assignments = []
            self._visited_route = []

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "model_loaded": self._model is not None,
                "model_version": self._model_version,
                "sequence_length": self._seq_length,
                "created_at": self._created_at,
                "classes": MOVEMENT_CLASSES,
                "drone_assignments": self._drone_assignments,
                "visited_coin_route": self._visited_route,
            }

    def predict_from_records(self, recent_records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Predict next movement, target Coin (1..20), map (X, Z) path, and 8 Drone intercepts."""
        with self._lock:
            if self._model is None or self._mean is None or self._std is None:
                return {
                    "model_loaded": False,
                    "predicted_class": 8,
                    "predicted_label": MOVEMENT_CLASSES[8],
                    "confidence": 0.0,
                    "probabilities": [0.0] * NUM_CLASSES,
                    "predicted_coin_id": 1,
                    "predicted_coin_name": coin_info_dict(0)["coin_name"],
                    "coin_confidence": 0.0,
                    "predicted_pos": {"x": 0.0, "z": 0.0},
                    "drone_assignments": [],
                    "model_version": 0,
                    "reason": "Model not trained yet.",
                }

            # At very start of Round 2 / Retry (< 5 steps), return learned Round-1 opening drone ambush targets
            if len(recent_records) < 5:
                top = self._drone_assignments[0] if self._drone_assignments else coin_info_dict(0)
                return {
                    "model_loaded": True,
                    "predicted_class": 8,
                    "predicted_label": MOVEMENT_CLASSES[8],
                    "confidence": float(top.get("confidence", 0.5)),
                    "probabilities": [0.0] * NUM_CLASSES,
                    "predicted_coin_id": int(top["coin_id"]),
                    "predicted_coin_name": str(top["coin_name"]),
                    "coin_confidence": float(top.get("confidence", 0.5)),
                    "predicted_pos": {"x": float(top["x"]), "z": float(top["z"])},
                    "drone_assignments": self._drone_assignments,
                    "model_version": self._model_version,
                    "reason": "memory_hotspot_opening",
                }

            tail = recent_records[-self._seq_length :]
            feats, _, _ = records_to_feature_matrix(tail)

            if len(feats) < self._seq_length:
                pad_len = self._seq_length - len(feats)
                pad = np.repeat(feats[:1], pad_len, axis=0)
                feats = np.concatenate([pad, feats], axis=0)

            normed = ((feats - self._mean) / self._std).astype(np.float32)
            tensor_in = torch.from_numpy(normed).unsqueeze(0)
            dir_probs_t, coin_probs_t, coord_norm_t = self._model.predict_all(tensor_in)

            dir_probs = dir_probs_t.squeeze(0).cpu().numpy()
            coin_probs = coin_probs_t.squeeze(0).cpu().numpy()
            coord_norm = coord_norm_t.squeeze(0).cpu().numpy()

            pred_idx = int(np.argmax(dir_probs))
            confidence = float(dir_probs[pred_idx])

            pred_coin_idx = int(np.argmax(coin_probs))
            coin_conf = float(coin_probs[pred_coin_idx])
            coin_meta = coin_info_dict(pred_coin_idx)

            pred_x = round(float(np.clip(coord_norm[0] * MAP_HALF_EXTENT, -65.0, 65.0)), 2)
            pred_z = round(float(np.clip(coord_norm[1] * MAP_HALF_EXTENT, -65.0, 65.0)), 2)

            # Drones A..D dynamically intercept top live LSTM-predicted coins;
            # Drones E..H guard the learned Round-1 opening/cover hotspot coins (deduplicated)
            live_ranked = [int(i) for i in np.argsort(-coin_probs)]
            assignments: List[Dict[str, Any]] = []
            used_coin_ids = set()

            for i in range(4):
                c_idx = live_ranked[i]
                info = coin_info_dict(c_idx)
                used_coin_ids.add(info["coin_id"])
                assignments.append(
                    {
                        "drone": DRONE_NAMES[i],
                        **info,
                        "confidence": round(float(coin_probs[c_idx]), 4),
                        "source": "lstm_live_intercept",
                    }
                )

            fallback_pool = list(self._drone_assignments) + [
                {**coin_info_dict(idx), "confidence": round(float(coin_probs[idx]), 4)}
                for idx in live_ranked
            ]
            d_ptr = 4
            for cand in fallback_pool:
                if d_ptr >= len(DRONE_NAMES):
                    break
                cid = int(cand["coin_id"])
                if cid in used_coin_ids:
                    continue
                used_coin_ids.add(cid)
                assignments.append(
                    {
                        "drone": DRONE_NAMES[d_ptr],
                        "coin_id": cid,
                        "coin_name": cand["coin_name"],
                        "x": float(cand["x"]),
                        "z": float(cand["z"]),
                        "confidence": float(cand.get("confidence", 0.3)),
                        "source": "lstm_route_memory",
                    }
                )
                d_ptr += 1

            return {
                "model_loaded": True,
                "predicted_class": pred_idx,
                "predicted_label": MOVEMENT_CLASSES[pred_idx],
                "confidence": round(confidence, 4),
                "probabilities": [round(float(p), 4) for p in dir_probs],
                "predicted_coin_id": coin_meta["coin_id"],
                "predicted_coin_name": coin_meta["coin_name"],
                "coin_confidence": round(coin_conf, 4),
                "predicted_pos": {"x": pred_x, "z": pred_z},
                "drone_assignments": assignments,
                "model_version": self._model_version,
                "reason": "ok",
            }
