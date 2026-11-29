"""Evaluation and honest baseline comparisons (movement + spatial coin/path) for PROJECT ECHO."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .preprocessing import (
    DIRECTION_VECTORS,
    MAP_HALF_EXTENT,
    MOVEMENT_CLASSES,
    NUM_CLASSES,
    SPATIAL_LOOKAHEAD,
)


def _most_frequent_in_window(seq_raw: np.ndarray, fallback_class: int) -> int:
    counts: Counter[int] = Counter()
    for step in seq_raw:
        dx, dz = float(step[5]), float(step[6])
        best_cls = fallback_class
        best_dist = 999.0
        for cls_idx, (vx, vz) in DIRECTION_VECTORS.items():
            dist = (dx - vx) ** 2 + (dz - vz) ** 2
            if dist < best_dist:
                best_dist = dist
                best_cls = cls_idx
        counts[best_cls] += 1
    return counts.most_common(1)[0][0] if counts else fallback_class


def predict_baseline_most_frequent(raw_test_sequences: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    if len(y_train) > 0:
        vals, cnts = np.unique(y_train, return_counts=True)
        train_mode = int(vals[np.argmax(cnts)])
    else:
        train_mode = 0
    return np.array([_most_frequent_in_window(seq, train_mode) for seq in raw_test_sequences], dtype=np.int64)


def predict_baseline_rule_based(raw_test_sequences: np.ndarray, last_dirs_test: np.ndarray) -> np.ndarray:
    preds: List[int] = []
    for seq, last_dir in zip(raw_test_sequences, last_dirs_test):
        last_step = seq[-1]
        velocity = float(last_step[4])
        dodge = float(last_step[9])
        enemy_dist = float(last_step[10])

        if velocity < 0.45 and int(last_dir) == 8:
            preds.append(8)
        elif enemy_dist < 7.5 and dodge > 0.5:
            if int(last_dir) == 2:
                preds.append(3)
            elif int(last_dir) == 3:
                preds.append(2)
            else:
                preds.append(int(last_dir))
        else:
            preds.append(int(last_dir))
    return np.array(preds, dtype=np.int64)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_lstm: np.ndarray,
    raw_test_sequences: np.ndarray,
    last_dirs_test: np.ndarray,
    y_train: np.ndarray,
    y_coin_true: Optional[np.ndarray] = None,
    y_coin_pred: Optional[np.ndarray] = None,
    last_coins_test: Optional[np.ndarray] = None,
    y_coord_true_norm: Optional[np.ndarray] = None,
    y_coord_pred_norm: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate LSTM and baselines on the identical chronological test split."""
    if len(y_true) == 0:
        empty_cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
        return {
            "lstm_accuracy": 0.0,
            "lstm_precision": 0.0,
            "lstm_recall": 0.0,
            "lstm_f1": 0.0,
            "baseline_freq_accuracy": 0.0,
            "baseline_rule_accuracy": 0.0,
            "lstm_coin_accuracy": 0.0,
            "baseline_coin_accuracy": 0.0,
            "lstm_spatial_error_m": 0.0,
            "baseline_spatial_error_m": 0.0,
            "confusion_matrix": empty_cm,
            "class_labels": MOVEMENT_CLASSES,
            "test_samples": 0,
        }

    lstm_acc = float(accuracy_score(y_true, y_pred_lstm))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred_lstm, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred_lstm, labels=list(range(NUM_CLASSES)))

    freq_preds = predict_baseline_most_frequent(raw_test_sequences, y_train)
    rule_preds = predict_baseline_rule_based(raw_test_sequences, last_dirs_test)
    freq_acc = float(accuracy_score(y_true, freq_preds))
    rule_acc = float(accuracy_score(y_true, rule_preds))

    # Coin destination accuracy (LSTM vs Static Current-Coin Persistence Baseline)
    lstm_coin_acc = 0.0
    baseline_coin_acc = 0.0
    if y_coin_true is not None and y_coin_pred is not None and len(y_coin_true) > 0:
        lstm_coin_acc = float(accuracy_score(y_coin_true, y_coin_pred))
        if last_coins_test is not None and len(last_coins_test) == len(y_coin_true):
            baseline_coin_acc = float(accuracy_score(y_coin_true, last_coins_test))

    # Spatial coordinate prediction error in meters (LSTM vs Linear Velocity Extrapolation Baseline)
    lstm_spatial_err = 0.0
    baseline_spatial_err = 0.0
    if y_coord_true_norm is not None and y_coord_pred_norm is not None and len(y_coord_true_norm) > 0:
        true_xy = y_coord_true_norm * MAP_HALF_EXTENT
        pred_xy = y_coord_pred_norm * MAP_HALF_EXTENT
        lstm_spatial_err = float(np.mean(np.linalg.norm(pred_xy - true_xy, axis=1)))

        # Baseline: linear velocity extrapolation over lookahead window
        dt_horizon = SPATIAL_LOOKAHEAD * 0.125
        cur_xy = raw_test_sequences[:, -1, 0:2]
        cur_vel = raw_test_sequences[:, -1, 2:4]
        lin_xy = np.clip(cur_xy + cur_vel * dt_horizon, -MAP_HALF_EXTENT, MAP_HALF_EXTENT)
        baseline_spatial_err = float(np.mean(np.linalg.norm(lin_xy - true_xy, axis=1)))

    return {
        "lstm_accuracy": round(lstm_acc, 4),
        "lstm_precision": round(float(precision), 4),
        "lstm_recall": round(float(recall), 4),
        "lstm_f1": round(float(f1), 4),
        "baseline_freq_accuracy": round(freq_acc, 4),
        "baseline_rule_accuracy": round(rule_acc, 4),
        "lstm_coin_accuracy": round(lstm_coin_acc, 4),
        "baseline_coin_accuracy": round(baseline_coin_acc, 4),
        "lstm_spatial_error_m": round(lstm_spatial_err, 2),
        "baseline_spatial_error_m": round(baseline_spatial_err, 2),
        "confusion_matrix": cm.tolist(),
        "class_labels": MOVEMENT_CLASSES,
        "test_samples": int(len(y_true)),
    }
