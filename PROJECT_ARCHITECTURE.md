# PROJECT ECHO — SYSTEM ARCHITECTURE

## 1. Overview
**PROJECT ECHO – The Enemy Remembers** is a modular 3D third-person survival game coupled to a real-time PyTorch LSTM deep learning pipeline. The system is designed to run **100% offline on Windows** either via a single-click desktop app launcher (`START_PROJECT_ECHO.bat`, where FastAPI serves the compiled production game + AI API on `127.0.0.1:8000`) or in split dev mode (`Vite :5173` + `FastAPI :8000`).

---

## 2. High-Level Architecture Diagram

```text
+-----------------------------------------------------------------------+
|                    3D GAME ENGINE (Three.js + TypeScript)             |
|                                                                       |
|  [IndustrialCity (5 Zones)]  <-->  [Rapier3D PhysicsWorld]            |
|  [PlayerController + Camera] <-->  [CombatSystem + Projectiles]       |
|  [NavGrid A* Pathfinding]    <-->  [EnemyManager: Scout/Hunter/Guard] |
|                                                                       |
|         | (8 Hz telemetry)                  ^ (~3 Hz cached pred)     |
|         v                                   |                         |
|  [MovementRecorder]  ----------->  [BackendClient (Async HTTP)]       |
|  [UIManager + Chart.js Dashboard]           |                         |
+---------------------------------------------|-------------------------+
                                              | HTTP / JSON (127.0.0.1:8000)
                                              v
+-----------------------------------------------------------------------+
|                 ADAPTIVE AI BACKEND (FastAPI + PyTorch)               |
|                                                                       |
|  POST /gameplay/record  --> [DatabaseManager (SQLite WAL)]            |
|  POST /training/start   --> [Background Thread: train_lstm_model()]   |
|                               |- Chronological Train/Val/Test Split   |
|                               |- Sliding Window (W=20, F=13)          |
|                               |- EchoMovementLSTM (2-layer, H=64)     |
|                               |- Baselines A & B Honest Evaluation    |
|                               '- Save Weights (.pt) + Metadata (.json)|
|  POST /prediction       --> [MovementPredictor (Cached CPU Model)]    |
|  GET  /metrics          --> [Training Runs + Live Accuracy + CM]      |
+-----------------------------------------------------------------------+
```

---

## 3. Data Flow Across Rounds

1. **Round 1 – The Observation (`traditional` AI):**
   - Enemies use A* pathfinding and direct line-of-sight aiming.
   - `MovementRecorder` captures 12 gameplay telemetry fields every `125 ms` (8 Hz) and uploads batches to SQLite.
2. **Training Screen (`POST /training/start`):**
   - Backend runs PyTorch training asynchronously in a worker thread while the UI polls `GET /training/status` to plot real-time training/validation loss curves.
   - Chronological evaluation computes accuracy, precision, recall, F1, confusion matrix, and compares against Baseline A (Most Frequent Previous Movement) and Baseline B (Rule-Based Predictor).
3. **Round 2 – The Hunt (`lstm` AI):**
   - `MovementPredictor` loads `backend/saved_models/echo_lstm_latest.pt`.
   - Every `350 ms`, the last 20 timesteps are sent to `POST /prediction` alongside the actual observed outcome of the previous prediction (for real-time accuracy measurement).
   - Enemies project the predicted direction into a 3D interception point for lead-aiming and flanking.
4. **Round 3+ – Adaptive Survival (`hybrid` AI & Rematch):**
   - Continues collecting new sequences and supports incremental fine-tuning (`continue_training=True`) or full retraining while preserving weights across restarts.
   - `POST /model/reset` cleanly wipes SQLite tables and `.pt` checkpoints when requested.
