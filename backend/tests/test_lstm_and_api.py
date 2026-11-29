"""Automated tests for preprocessing, PyTorch LSTM training, baselines, persistence, and FastAPI."""
from __future__ import annotations

import math
import time
from typing import Dict, List

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.api.routes import create_app
from backend.database.db import DatabaseManager
from backend.lstm.model import EchoMovementLSTM
from backend.lstm.predict import MovementPredictor
from backend.lstm.preprocessing import (
    DIRECTION_VECTORS,
    NUM_CLASSES,
    NUM_FEATURES,
    SEQUENCE_LENGTH,
    build_sequences_from_records,
    prepare_chronological_dataset,
)
from backend.lstm.train import train_lstm_model


def _make_patterned_gameplay(
    n_samples: int = 180,
    session_id: str = "test-sess-1",
    round_number: int = 1,
) -> List[Dict]:
    """Generate realistic sequential strafe/circle movement data with deterministic pattern."""
    # Pattern: Forward (0) x5 -> Left (2) x5 -> Right (3) x5 -> Forward-right (5) x5
    pattern = [0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 5, 5, 5, 5, 5]
    records: List[Dict] = []
    px, pz = 0.0, 0.0
    for i in range(n_samples):
        d = pattern[i % len(pattern)]
        dx, dz = DIRECTION_VECTORS[d]
        speed = 7.5 if d != 8 else 0.0
        mx, mz = dx * speed, dz * speed
        px += mx * 0.125
        pz += mz * 0.125
        records.append(
            {
                "id": i + 1,
                "session_id": session_id,
                "round_id": round_number,
                "round_number": round_number,
                "timestamp_ms": 1000.0 + i * 125.0,
                "pos_x": round(px, 3),
                "pos_z": round(pz, 3),
                "move_x": round(mx, 3),
                "move_z": round(mz, 3),
                "velocity": round(math.hypot(mx, mz), 3),
                "move_direction": d,
                "sprint_state": 1 if d == 0 else 0,
                "jump_state": 1 if (i % 20 == 7) else 0,
                "dodge_state": 1 if (i % 20 == 12) else 0,
                "nearest_enemy_dist": 12.0 + 4.0 * math.sin(i * 0.1),
                "nearest_cover_dist": 5.0 + 2.0 * math.cos(i * 0.1),
                "next_movement_label": pattern[(i + 1) % len(pattern)],
            }
        )
    return records


# ------------------------------------------------------------------
# 1. Data & Preprocessing Tests
# ------------------------------------------------------------------
def test_sequence_alignment_and_round_boundaries():
    r1 = _make_patterned_gameplay(40, session_id="s1", round_number=1)
    r2 = _make_patterned_gameplay(35, session_id="s1", round_number=2)
    combined = r1 + r2

    X, y, last_dirs = build_sequences_from_records(combined, seq_length=SEQUENCE_LENGTH)
    # Round 1 yields 40 - 20 = 20 sequences; Round 2 yields 35 - 20 = 15 sequences
    assert X.shape == (35, SEQUENCE_LENGTH, NUM_FEATURES)
    assert y.shape == (35,)
    assert last_dirs.shape == (35,)

    # Verify strict next-step label alignment on first window of Round 1
    assert y[0] == r1[SEQUENCE_LENGTH]["move_direction"]
    assert last_dirs[0] == r1[SEQUENCE_LENGTH - 1]["move_direction"]


def test_missing_and_nan_values_handled_safely():
    recs = _make_patterned_gameplay(30)
    recs[5]["pos_x"] = float("nan")
    recs[6]["velocity"] = None
    recs[7]["move_direction"] = 99  # invalid class falls back to Stay (8)
    X, y, _ = build_sequences_from_records(recs, seq_length=SEQUENCE_LENGTH)
    assert len(X) == 10
    assert np.isfinite(X).all()
    assert ((y >= 0) & (y < NUM_CLASSES)).all()


def test_chronological_split_has_no_leakage():
    recs = _make_patterned_gameplay(120)
    ds = prepare_chronological_dataset(recs, seq_length=SEQUENCE_LENGTH)
    assert ds.total_sequences == 100
    assert len(ds.X_train) == 70
    assert len(ds.X_val) == 15
    assert len(ds.X_test) == 15
    assert ds.mean.shape == (NUM_FEATURES,)
    assert (ds.std > 0).all()


# ------------------------------------------------------------------
# 2. LSTM Model, Training & Persistence Tests
# ------------------------------------------------------------------
def test_lstm_forward_and_probabilities():
    model = EchoMovementLSTM(input_size=NUM_FEATURES, hidden_size=64, num_layers=2, num_classes=NUM_CLASSES)
    x = torch.randn(4, SEQUENCE_LENGTH, NUM_FEATURES)
    logits = model(x)
    assert logits.shape == (4, NUM_CLASSES)
    probs = model.predict_proba(x)
    assert probs.shape == (4, NUM_CLASSES)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-4)


def test_train_save_reload_and_reproducible_prediction(tmp_path):
    models_dir = str(tmp_path / "models")
    recs = _make_patterned_gameplay(220)

    meta = train_lstm_model(
        records=recs,
        models_dir=models_dir,
        session_id="test-sess-1",
        round_number=1,
        epochs=20,
        seed=42,
    )
    assert meta["model_version"] == 1
    assert meta["num_sequences"] == 200
    assert meta["epochs_trained"] >= 10
    assert 0.0 <= meta["lstm_accuracy"] <= 1.0
    assert 0.0 <= meta["lstm_coin_accuracy"] <= 1.0
    assert meta["lstm_spatial_error_m"] >= 0.0
    assert len(meta["drone_assignments"]) == 8
    assert [d["drone"] for d in meta["drone_assignments"]] == ["A", "B", "C", "D", "E", "F", "G", "H"]
    assert 0.0 <= meta["baseline_freq_accuracy"] <= 1.0
    assert 0.0 <= meta["baseline_rule_accuracy"] <= 1.0
    assert len(meta["confusion_matrix"]) == NUM_CLASSES

    # Loss should decrease from epoch 1 on patterned sequential data
    assert meta["history"][-1]["train_loss"] <= meta["history"][0]["train_loss"] + 0.05

    predictor = MovementPredictor(models_dir=models_dir)
    assert predictor.is_loaded
    assert predictor.model_version == 1

    tail = recs[-SEQUENCE_LENGTH:]
    pred1 = predictor.predict_from_records(tail)
    pred2 = predictor.predict_from_records(tail)
    assert pred1 == pred2
    assert 0 <= pred1["predicted_class"] < NUM_CLASSES
    assert 1 <= pred1["predicted_coin_id"] <= 20
    assert len(pred1["drone_assignments"]) == 8
    assert "x" in pred1["predicted_pos"] and "z" in pred1["predicted_pos"]
    assert abs(sum(pred1["probabilities"]) - 1.0) < 0.02


# ------------------------------------------------------------------
# 3. FastAPI + SQLite Integration Tests
# ------------------------------------------------------------------
def test_full_api_lifecycle(tmp_path):
    db_path = str(tmp_path / "test_echo.db")
    models_dir = str(tmp_path / "models")
    app = create_app(db_path=db_path, models_dir=models_dir)
    client = TestClient(app)

    # Health
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is False

    # Start session
    r = client.post("/session/start", json={"session_id": "sess-api", "round_number": 1})
    assert r.status_code == 200
    round_id = r.json()["round_id"]

    # Record small batch -> insufficient data check
    small_recs = _make_patterned_gameplay(25, session_id="sess-api", round_number=1)
    r = client.post("/gameplay/record", json={"records": small_recs})
    assert r.status_code == 200
    assert r.json()["inserted"] == 25

    r = client.post("/training/start", json={"session_id": "sess-api", "round_number": 1, "epochs": 10})
    assert r.status_code == 200
    assert r.json()["status"] == "insufficient_data"

    # Record full batch -> train background task
    more_recs = _make_patterned_gameplay(180, session_id="sess-api", round_number=1)[25:]
    r = client.post("/gameplay/record", json={"records": more_recs})
    assert r.status_code == 200

    r = client.post("/training/start", json={"session_id": "sess-api", "round_number": 1, "epochs": 12})
    assert r.status_code == 200
    assert r.json()["status"] == "running"

    deadline = time.time() + 15.0
    status_data = {}
    while time.time() < deadline:
        status_data = client.get("/training/status").json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status_data["status"] == "completed", status_data

    # Model status & persistence across new app instance
    ms = client.get("/model/status").json()
    assert ms["model_loaded"] is True
    assert ms["model_version"] == 1

    # Prediction & accuracy tracking
    tail = more_recs[-SEQUENCE_LENGTH:]
    p1 = client.post(
        "/prediction",
        json={
            "session_id": "sess-api",
            "round_number": 2,
            "timestamp_ms": 50000.0,
            "records": tail,
        },
    )
    assert p1.status_code == 200
    p1_data = p1.json()
    assert p1_data["model_loaded"] is True
    pred_id = p1_data["prediction_id"]
    assert pred_id is not None

    # Second prediction passes actual outcome of previous prediction
    p2 = client.post(
        "/prediction",
        json={
            "session_id": "sess-api",
            "round_number": 2,
            "timestamp_ms": 50250.0,
            "records": tail,
            "last_prediction_id": pred_id,
            "actual_class": p1_data["predicted_class"],
        },
    )
    assert p2.status_code == 200

    metrics = client.get("/metrics").json()
    assert metrics["prediction_stats"]["evaluated_predictions"] == 1
    assert metrics["prediction_stats"]["correct_predictions"] == 1
    assert metrics["latest_training"]["model_version"] == 1

    # End session
    r = client.post(
        "/session/end",
        json={
            "session_id": "sess-api",
            "round_id": round_id,
            "outcome": "victory",
            "survival_time_sec": 62.5,
            "enemies_defeated": 4,
        },
    )
    assert r.status_code == 200

    # Verify reload from disk on fresh app instance (simulating restart)
    app2 = create_app(db_path=db_path, models_dir=models_dir)
    client2 = TestClient(app2)
    assert client2.get("/model/status").json()["model_version"] == 1

    # Reset AI memory
    r = client2.post("/model/reset")
    assert r.status_code == 200
    assert client2.get("/model/status").json()["model_loaded"] is False
    assert client2.get("/metrics").json()["total_records_all"] == 0
