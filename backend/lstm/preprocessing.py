"""Preprocessing, 20-coin spatial landmarks, and sliding-window sequence generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MOVEMENT_CLASSES: List[str] = [
    "Forward",        # 0
    "Backward",       # 1
    "Left",           # 2
    "Right",          # 3
    "Forward-left",   # 4
    "Forward-right",  # 5
    "Backward-left",  # 6
    "Backward-right", # 7
    "Stay",           # 8
]

NUM_CLASSES = len(MOVEMENT_CLASSES)
SEQUENCE_LENGTH = 20
SPATIAL_LOOKAHEAD = 12  # ~1.5s ahead at 8 Hz

MAP_HALF_EXTENT = 70.0

# 20 Fixed Coin Landmarks (ID 1..20, Name, X, Z) across all 5 city zones
COIN_LOCATIONS: List[Tuple[int, str, float, float]] = [
    (1, "Main St West", -10.0, 2.0),
    (2, "Main St Center", 0.0, -2.0),
    (3, "Main St East", 12.0, 4.0),
    (4, "Crossroad Hub", 26.0, -2.0),
    (5, "Warehouse Gate", -26.0, -26.0),
    (6, "Warehouse Core", -40.0, -34.0),
    (7, "Warehouse Terminal", -49.0, -51.0),
    (8, "Warehouse North", -34.0, -48.0),
    (9, "Combat West", -10.0, -28.0),
    (10, "Combat Neon Cover", 2.0, -31.0),
    (11, "Combat East", 14.0, -28.0),
    (12, "Combat North", 4.0, -45.0),
    (13, "Alley Bldg 1", -36.0, 26.0),
    (14, "Last Bldg SW", -44.0, 42.0),
    (15, "Alley Corridor", -20.0, 38.0),
    (16, "Alley Bldg 5", 12.0, 34.0),
    (17, "Last Bldg SE", 14.0, 50.0),
    (18, "Substation Entry", 38.0, 22.0),
    (19, "Silo Yard Rear", 46.0, 47.0),
    (20, "East Outpost", 46.0, -24.0),
]

NUM_COINS = len(COIN_LOCATIONS)
DRONE_NAMES = ["A", "B", "C", "D", "E", "F", "G", "H"]

DIRECTION_VECTORS: Dict[int, Tuple[float, float]] = {
    0: (0.0, -1.0),
    1: (0.0, 1.0),
    2: (-1.0, 0.0),
    3: (1.0, 0.0),
    4: (-0.7071, -0.7071),
    5: (0.7071, -0.7071),
    6: (-0.7071, 0.7071),
    7: (0.7071, 0.7071),
    8: (0.0, 0.0),
}

FEATURE_NAMES: List[str] = [
    "pos_x",
    "pos_z",
    "move_x",
    "move_z",
    "velocity",
    "dir_x",
    "dir_z",
    "sprint_state",
    "jump_state",
    "dodge_state",
    "nearest_enemy_dist",
    "nearest_cover_dist",
    "dt_sec",
    "nearest_coin_dist",
    "coin_norm_idx",
]

NUM_FEATURES = len(FEATURE_NAMES)


def nearest_coin_info(x: float, z: float) -> Tuple[int, float]:
    """Return (0-based coin_index, euclidean_distance) for coordinates (x, z)."""
    best_idx = 0
    best_dist = 1e9
    for idx, (_, _, cx, cz) in enumerate(COIN_LOCATIONS):
        d = float(np.hypot(cx - x, cz - z))
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx, best_dist


def coin_info_dict(coin_idx: int) -> Dict[str, Any]:
    cid, name, cx, cz = COIN_LOCATIONS[coin_idx % NUM_COINS]
    return {"coin_id": cid, "coin_name": name, "x": cx, "z": cz}


def extract_coin_hotspots(records: List[Dict[str, Any]]) -> Tuple[List[int], List[Dict[str, Any]]]:
    """
    Analyze historical records chronologically to extract:
    1. Ordered coin visit sequence (e.g., [1, 2, 3, 14])
    2. Ranked coin/building hotspots weighted by proximity and cover camping.
    """
    if not records:
        return [], []

    counts = np.zeros(NUM_COINS, dtype=np.float64)
    ordered_route: List[int] = []
    for rec in records:
        px = _safe_float(rec.get("pos_x"))
        pz = _safe_float(rec.get("pos_z"))
        cover_d = _safe_float(rec.get("nearest_cover_dist"), 25.0)
        c_idx, c_dist = nearest_coin_info(px, pz)
        cid = c_idx + 1
        # Record ordered coin visits when player gets close to a coin or lingers in its sector
        if c_dist < 14.0 and (not ordered_route or ordered_route[-1] != cid):
            ordered_route.append(cid)
        proximity_bonus = 2.5 if c_dist < 8.0 else (1.4 if c_dist < 16.0 else 0.4)
        cover_bonus = 1.4 if cover_d < 7.5 else 1.0
        counts[c_idx] += proximity_bonus * cover_bonus

    total = float(counts.sum()) or 1.0
    ranked: List[Dict[str, Any]] = []
    for idx in np.argsort(-counts):
        cid, name, cx, cz = COIN_LOCATIONS[int(idx)]
        ranked.append(
            {
                "coin_id": cid,
                "coin_name": name,
                "x": cx,
                "z": cz,
                "score": round(float(counts[idx] / total), 4),
            }
        )
    return ordered_route[:20], ranked


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def _safe_direction(val: Any) -> int:
    try:
        idx = int(val)
        if 0 <= idx < NUM_CLASSES:
            return idx
    except (TypeError, ValueError):
        pass
    return 8


def records_to_feature_matrix(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert chronologically ordered records into (features, directions, nearest_coin_indices)."""
    n = len(records)
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    dirs = np.zeros((n,), dtype=np.int64)
    coin_indices = np.zeros((n,), dtype=np.int64)

    prev_ts: Optional[float] = None
    for i, rec in enumerate(records):
        d = _safe_direction(rec.get("move_direction", 8))
        dirs[i] = d
        dx, dz = DIRECTION_VECTORS[d]

        ts = _safe_float(rec.get("timestamp_ms"), float(i * 125))
        dt_sec = 0.125 if prev_ts is None else float(np.clip((ts - prev_ts) / 1000.0, 0.02, 0.5))
        prev_ts = ts

        px = float(np.clip(_safe_float(rec.get("pos_x")), -MAP_HALF_EXTENT, MAP_HALF_EXTENT))
        pz = float(np.clip(_safe_float(rec.get("pos_z")), -MAP_HALF_EXTENT, MAP_HALF_EXTENT))
        c_idx, c_dist = nearest_coin_info(px, pz)
        coin_indices[i] = c_idx

        feats[i, 0] = px
        feats[i, 1] = pz
        feats[i, 2] = np.clip(_safe_float(rec.get("move_x")), -30.0, 30.0)
        feats[i, 3] = np.clip(_safe_float(rec.get("move_z")), -30.0, 30.0)
        feats[i, 4] = np.clip(_safe_float(rec.get("velocity")), 0.0, 30.0)
        feats[i, 5] = dx
        feats[i, 6] = dz
        feats[i, 7] = 1.0 if _safe_float(rec.get("sprint_state")) > 0.5 else 0.0
        feats[i, 8] = 1.0 if _safe_float(rec.get("jump_state")) > 0.5 else 0.0
        feats[i, 9] = 1.0 if _safe_float(rec.get("dodge_state")) > 0.5 else 0.0
        feats[i, 10] = np.clip(_safe_float(rec.get("nearest_enemy_dist"), 50.0), 0.0, 150.0)
        feats[i, 11] = np.clip(_safe_float(rec.get("nearest_cover_dist"), 25.0), 0.0, 150.0)
        feats[i, 12] = dt_sec
        feats[i, 13] = float(np.clip(c_dist, 0.0, 150.0))
        feats[i, 14] = float(c_idx) / max(1, NUM_COINS - 1)

    return feats, dirs, coin_indices


@dataclass
class PreparedDataset:
    """Chronologically split and normalized sequence dataset (direction + coin + map coords)."""

    X_train: np.ndarray
    y_train: np.ndarray
    y_coin_train: np.ndarray
    y_coord_train: np.ndarray

    X_val: np.ndarray
    y_val: np.ndarray
    y_coin_val: np.ndarray
    y_coord_val: np.ndarray

    X_test: np.ndarray
    y_test: np.ndarray
    y_coin_test: np.ndarray
    y_coord_test: np.ndarray

    raw_last_dirs_test: np.ndarray
    raw_last_coins_test: np.ndarray
    raw_test_sequences: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    class_distribution: Dict[str, int]
    visited_coin_route: List[int]
    coin_hotspots: List[Dict[str, Any]]
    total_records: int
    total_sequences: int


def build_sequences_with_spatial_targets(
    records: List[Dict[str, Any]],
    seq_length: int = SEQUENCE_LENGTH,
    lookahead_steps: int = SPATIAL_LOOKAHEAD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding-window sequences without crossing session/round boundaries.
    Returns (X, y_dir, y_coin, y_coord_norm, last_dirs, last_coins).
    """
    if not records or len(records) <= seq_length:
        return (
            np.empty((0, seq_length, NUM_FEATURES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    groups: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("session_id", "default")), int(rec.get("round_number", 1)))
        groups.setdefault(key, []).append(rec)

    all_X: List[np.ndarray] = []
    all_y_dir: List[int] = []
    all_y_coin: List[int] = []
    all_y_coord: List[List[float]] = []
    all_last_dir: List[int] = []
    all_last_coin: List[int] = []

    for _, grp in groups.items():
        grp_sorted = sorted(grp, key=lambda r: (_safe_float(r.get("timestamp_ms")), int(r.get("id", 0))))
        if len(grp_sorted) <= seq_length:
            continue

        feats, dirs, coin_idxs = records_to_feature_matrix(grp_sorted)
        last_idx = len(grp_sorted) - 1
        for t in range(seq_length - 1, last_idx):
            window = feats[t - seq_length + 1 : t + 1]
            future_idx = min(last_idx, t + lookahead_steps)
            fx = float(feats[future_idx, 0])
            fz = float(feats[future_idx, 1])

            all_X.append(window)
            all_y_dir.append(int(dirs[t + 1]))
            all_y_coin.append(int(coin_idxs[future_idx]))
            all_y_coord.append([fx / MAP_HALF_EXTENT, fz / MAP_HALF_EXTENT])
            all_last_dir.append(int(dirs[t]))
            all_last_coin.append(int(coin_idxs[t]))

    if not all_X:
        return (
            np.empty((0, seq_length, NUM_FEATURES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    return (
        np.stack(all_X, axis=0).astype(np.float32),
        np.array(all_y_dir, dtype=np.int64),
        np.array(all_y_coin, dtype=np.int64),
        np.array(all_y_coord, dtype=np.float32),
        np.array(all_last_dir, dtype=np.int64),
        np.array(all_last_coin, dtype=np.int64),
    )


def build_sequences_from_records(
    records: List[Dict[str, Any]],
    seq_length: int = SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backwards-compatible wrapper returning (X, y_dir, last_dirs)."""
    X, y_dir, _, _, last_dirs, _ = build_sequences_with_spatial_targets(records, seq_length=seq_length)
    return X, y_dir, last_dirs


def prepare_chronological_dataset(
    records: List[Dict[str, Any]],
    seq_length: int = SEQUENCE_LENGTH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> PreparedDataset:
    """Split sequences chronologically into train/val/test and fit normalization ONLY on train."""
    X, y_dir, y_coin, y_coord, last_dirs, last_coins = build_sequences_with_spatial_targets(
        records, seq_length=seq_length
    )
    n = len(X)
    if n < 10:
        raise ValueError(f"Insufficient sequence data ({n} sequences). Need at least 10 sequences.")

    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    if val_end >= n:
        val_end = max(train_end + 1, n - 1)

    X_train_raw = X[:train_end]
    y_train, y_coin_train, y_coord_train = y_dir[:train_end], y_coin[:train_end], y_coord[:train_end]

    X_val_raw = X[train_end:val_end]
    y_val, y_coin_val, y_coord_val = y_dir[train_end:val_end], y_coin[train_end:val_end], y_coord[train_end:val_end]

    X_test_raw = X[val_end:]
    y_test, y_coin_test, y_coord_test = y_dir[val_end:], y_coin[val_end:], y_coord[val_end:]
    last_dirs_test = last_dirs[val_end:]
    last_coins_test = last_coins[val_end:]

    if len(X_test_raw) == 0:
        X_test_raw = X_val_raw
        y_test, y_coin_test, y_coord_test = y_val, y_coin_val, y_coord_val
        last_dirs_test = last_dirs[train_end:val_end]
        last_coins_test = last_coins[train_end:val_end]

    flat_train = X_train_raw.reshape(-1, NUM_FEATURES)
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = flat_train.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)

    X_train = ((X_train_raw - mean) / std).astype(np.float32)
    X_val = ((X_val_raw - mean) / std).astype(np.float32)
    X_test = ((X_test_raw - mean) / std).astype(np.float32)

    dist = {MOVEMENT_CLASSES[i]: int((y_dir == i).sum()) for i in range(NUM_CLASSES)}
    visited_route, hotspots = extract_coin_hotspots(records)

    return PreparedDataset(
        X_train=X_train,
        y_train=y_train,
        y_coin_train=y_coin_train,
        y_coord_train=y_coord_train,
        X_val=X_val,
        y_val=y_val,
        y_coin_val=y_coin_val,
        y_coord_val=y_coord_val,
        X_test=X_test,
        y_test=y_test,
        y_coin_test=y_coin_test,
        y_coord_test=y_coord_test,
        raw_last_dirs_test=last_dirs_test,
        raw_last_coins_test=last_coins_test,
        raw_test_sequences=X_test_raw,
        mean=mean,
        std=std,
        class_distribution=dist,
        visited_coin_route=visited_route,
        coin_hotspots=hotspots,
        total_records=len(records),
        total_sequences=n,
    )
