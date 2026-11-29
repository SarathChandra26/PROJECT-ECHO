"""Real PyTorch training pipeline with multi-task spatial coin + movement prediction."""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .evaluate import evaluate_predictions
from .model import EchoMovementLSTM
from .preprocessing import (
    COIN_LOCATIONS,
    DRONE_NAMES,
    FEATURE_NAMES,
    MAP_HALF_EXTENT,
    MOVEMENT_CLASSES,
    NUM_CLASSES,
    NUM_COINS,
    NUM_FEATURES,
    SEQUENCE_LENGTH,
    coin_info_dict,
    prepare_chronological_dataset,
)

DEFAULT_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
MIN_SEQUENCES_REQUIRED = 40


def _set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_class_weights(targets: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(targets, minlength=num_classes).astype(np.float32)
    weights = np.where(counts > 0, 1.0 / np.sqrt(np.maximum(counts, 1.0)), 0.0)
    nonzero = weights[counts > 0]
    if len(nonzero) > 0:
        weights = weights / np.mean(nonzero)
    weights = np.where(counts == 0, 0.5, weights)
    return torch.tensor(weights, dtype=torch.float32)


def get_latest_model_path(models_dir: Optional[str] = None) -> str:
    base = models_dir or DEFAULT_MODELS_DIR
    return os.path.join(base, "echo_lstm_latest.pt")


def get_metadata_path(models_dir: Optional[str] = None) -> str:
    base = models_dir or DEFAULT_MODELS_DIR
    return os.path.join(base, "echo_lstm_metadata.json")


def load_saved_metadata(models_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = get_metadata_path(models_dir)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_initial_drone_assignments(
    model: EchoMovementLSTM,
    X_all: np.ndarray,
    hotspots: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Use the trained PyTorch LSTM's opening & full-round coin probability predictions
    to assign Drones A..H to the 8 highest-probability target coins / map buildings.
    """
    model.eval()
    with torch.no_grad():
        x_t = torch.from_numpy(X_all)
        _, coin_probs, _ = model.predict_all(x_t)
        probs_np = coin_probs.cpu().numpy()

    # Weight early-round trajectories heavily so drones ambush the player's opening route
    early_slice = probs_np[: min(40, len(probs_np))]
    blended_scores = 0.6 * early_slice.mean(axis=0) + 0.4 * probs_np.mean(axis=0)

    # Slight blend with observed hotspot visit share for unvisited tie-breaking
    hotspot_vec = np.zeros(NUM_COINS, dtype=np.float32)
    for h in hotspots:
        hotspot_vec[int(h["coin_id"]) - 1] = float(h.get("score", 0.0))
    combined = 0.8 * blended_scores + 0.2 * hotspot_vec

    ranked_coin_indices = [int(i) for i in np.argsort(-combined)]
    assignments: List[Dict[str, Any]] = []
    for d_idx, drone_name in enumerate(DRONE_NAMES):
        c_idx = ranked_coin_indices[d_idx % len(ranked_coin_indices)]
        info = coin_info_dict(c_idx)
        assignments.append(
            {
                "drone": drone_name,
                **info,
                "confidence": round(float(combined[c_idx]), 4),
                "source": "lstm_route_memory",
            }
        )
    return assignments


def train_lstm_model(
    records: List[Dict[str, Any]],
    models_dir: Optional[str] = None,
    session_id: Optional[str] = None,
    round_number: int = 1,
    epochs: int = 35,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    patience: int = 8,
    continue_training: bool = False,
    seed: int = 42,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Train (or continue training) the multi-task EchoMovementLSTM on recorded gameplay
    sequences (movement direction + 20-coin spatial destination + map (X, Z) path).
    """
    _set_seeds(seed)
    save_dir = models_dir or DEFAULT_MODELS_DIR
    os.makedirs(save_dir, exist_ok=True)

    dataset = prepare_chronological_dataset(records, seq_length=SEQUENCE_LENGTH)
    if dataset.total_sequences < MIN_SEQUENCES_REQUIRED:
        raise ValueError(
            f"Insufficient training sequences: {dataset.total_sequences} available, "
            f"need at least {MIN_SEQUENCES_REQUIRED}."
        )

    device = torch.device("cpu")
    latest_path = get_latest_model_path(save_dir)
    prev_meta = load_saved_metadata(save_dir)
    next_version = (int(prev_meta["model_version"]) + 1) if prev_meta and "model_version" in prev_meta else 1

    model = EchoMovementLSTM(
        input_size=NUM_FEATURES,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_classes=NUM_CLASSES,
        num_coins=NUM_COINS,
        dropout=dropout,
    ).to(device)

    effective_lr = learning_rate
    if continue_training and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        cfg = ckpt.get("config", {})
        if (
            cfg.get("input_size") == NUM_FEATURES
            and cfg.get("hidden_size") == hidden_size
            and cfg.get("num_layers") == num_layers
            and cfg.get("num_coins") == NUM_COINS
        ):
            model.load_state_dict(ckpt["state_dict"])
            effective_lr = min(learning_rate, 5e-4)

    dir_weights = _compute_class_weights(dataset.y_train, NUM_CLASSES).to(device)
    coin_weights = _compute_class_weights(dataset.y_coin_train, NUM_COINS).to(device)
    dir_criterion = nn.CrossEntropyLoss(weight=dir_weights)
    coin_criterion = nn.CrossEntropyLoss(weight=coin_weights)
    coord_criterion = nn.SmoothL1Loss()

    optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr, weight_decay=1e-4)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(dataset.X_train),
            torch.from_numpy(dataset.y_train),
            torch.from_numpy(dataset.y_coin_train),
            torch.from_numpy(dataset.y_coord_train),
        ),
        batch_size=min(batch_size, max(4, len(dataset.X_train))),
        shuffle=True,
    )
    X_val_t = torch.from_numpy(dataset.X_val).to(device)
    y_val_t = torch.from_numpy(dataset.y_val).to(device)
    y_coin_val_t = torch.from_numpy(dataset.y_coin_val).to(device)
    y_coord_val_t = torch.from_numpy(dataset.y_coord_val).to(device)

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0

        for xb, yb_dir, yb_coin, yb_coord in train_loader:
            xb = xb.to(device)
            yb_dir = yb_dir.to(device)
            yb_coin = yb_coin.to(device)
            yb_coord = yb_coord.to(device)

            optimizer.zero_grad()
            dir_logits, coin_logits, coord_pred = model.forward_all(xb)
            loss = (
                0.6 * dir_criterion(dir_logits, yb_dir)
                + 1.3 * coin_criterion(coin_logits, yb_coin)
                + 4.0 * coord_criterion(coord_pred, yb_coord)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
            total_items += len(xb)

        train_loss = running_loss / max(1, total_items)

        model.eval()
        with torch.no_grad():
            v_dir, v_coin, v_coord = model.forward_all(X_val_t)
            val_loss = float(
                (
                    0.6 * dir_criterion(v_dir, y_val_t)
                    + 1.3 * coin_criterion(v_coin, y_coin_val_t)
                    + 4.0 * coord_criterion(v_coord, y_coord_val_t)
                ).item()
            )
            val_acc = float((torch.argmax(v_dir, dim=-1) == y_val_t).float().mean().item())
            val_coin_acc = float((torch.argmax(v_coin, dim=-1) == y_coin_val_t).float().mean().item())

        epoch_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_acc, 4),
            "val_coin_accuracy": round(val_coin_acc, 4),
        }
        history.append(epoch_entry)

        if progress_callback is not None:
            progress_callback(
                {
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "train_loss": epoch_entry["train_loss"],
                    "val_loss": epoch_entry["val_loss"],
                    "val_accuracy": epoch_entry["val_accuracy"],
                    "val_coin_accuracy": epoch_entry["val_coin_accuracy"],
                }
            )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and epoch >= 10:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        X_test_t = torch.from_numpy(dataset.X_test).to(device)
        t_dir, t_coin, t_coord = model.forward_all(X_test_t)
        y_pred_test = torch.argmax(t_dir, dim=-1).cpu().numpy()
        y_coin_pred_test = torch.argmax(t_coin, dim=-1).cpu().numpy()
        y_coord_pred_test = t_coord.cpu().numpy()

    eval_metrics = evaluate_predictions(
        y_true=dataset.y_test,
        y_pred_lstm=y_pred_test,
        raw_test_sequences=dataset.raw_test_sequences,
        last_dirs_test=dataset.raw_last_dirs_test,
        y_train=dataset.y_train,
        y_coin_true=dataset.y_coin_test,
        y_coin_pred=y_coin_pred_test,
        last_coins_test=dataset.raw_last_coins_test,
        y_coord_true_norm=dataset.y_coord_test,
        y_coord_pred_norm=y_coord_pred_test,
    )

    X_all = np.concatenate([dataset.X_train, dataset.X_val, dataset.X_test], axis=0)
    drone_assignments = _compute_initial_drone_assignments(model, X_all, dataset.coin_hotspots)

    created_at = datetime.now(timezone.utc).isoformat()
    versioned_path = os.path.join(save_dir, f"echo_lstm_v{next_version}.pt")

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": model.get_config(),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_names": FEATURE_NAMES,
        "scaler_mean": dataset.mean.tolist(),
        "scaler_std": dataset.std.tolist(),
        "label_mapping": {i: name for i, name in enumerate(MOVEMENT_CLASSES)},
        "coin_locations": COIN_LOCATIONS,
        "drone_assignments": drone_assignments,
        "visited_coin_route": dataset.visited_coin_route,
        "coin_hotspots": dataset.coin_hotspots[:8],
        "model_version": next_version,
        "created_at": created_at,
        "round_number": round_number,
        "session_id": session_id,
    }
    torch.save(checkpoint, latest_path)
    torch.save(checkpoint, versioned_path)

    metadata = {
        "session_id": session_id,
        "round_number": round_number,
        "model_version": next_version,
        "created_at": created_at,
        "dataset_size": dataset.total_records,
        "num_sequences": dataset.total_sequences,
        "train_size": int(len(dataset.X_train)),
        "val_size": int(len(dataset.X_val)),
        "test_size": int(len(dataset.X_test)),
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "best_val_loss": round(best_val_loss, 5),
        "lstm_accuracy": eval_metrics["lstm_accuracy"],
        "lstm_precision": eval_metrics["lstm_precision"],
        "lstm_recall": eval_metrics["lstm_recall"],
        "lstm_f1": eval_metrics["lstm_f1"],
        "baseline_freq_accuracy": eval_metrics["baseline_freq_accuracy"],
        "baseline_rule_accuracy": eval_metrics["baseline_rule_accuracy"],
        "lstm_coin_accuracy": eval_metrics["lstm_coin_accuracy"],
        "baseline_coin_accuracy": eval_metrics["baseline_coin_accuracy"],
        "lstm_spatial_error_m": eval_metrics["lstm_spatial_error_m"],
        "baseline_spatial_error_m": eval_metrics["baseline_spatial_error_m"],
        "confusion_matrix": eval_metrics["confusion_matrix"],
        "history": history,
        "class_distribution": dataset.class_distribution,
        "visited_coin_route": dataset.visited_coin_route,
        "drone_assignments": drone_assignments,
        "coin_hotspots": dataset.coin_hotspots[:8],
        "model_path": latest_path,
        "continued_from_previous": bool(continue_training and prev_meta is not None),
    }

    with open(get_metadata_path(save_dir), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata
