# PROJECT ECHO – The Enemy Remembers

> **A 3D First-Person Survival Game Powered by a Real PyTorch LSTM Neural Network That Learns Your Gameplay Route and Adapts Enemy Tactics Across Rounds.**

![Three.js](https://img.shields.io/badge/3D_Engine-Three.js-000000?style=flat-square&logo=threedotjs)
![TypeScript](https://img.shields.io/badge/Frontend-TypeScript_%2B_Vite-3178C6?style=flat-square&logo=typescript)
![Rapier3D](https://img.shields.io/badge/Physics-Rapier3D_WASM-orange?style=flat-square)
![PyTorch](https://img.shields.io/badge/Deep_Learning-PyTorch_LSTM-EE4C2C?style=flat-square&logo=pytorch)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI_%2B_SQLite-009688?style=flat-square&logo=fastapi)

---

## Overview

**PROJECT ECHO** drops you as a first-person soldier inside a dark, abandoned industrial city patrolled by **8 autonomous combat drones (`Drone A` – `Drone H`)** and scattered with **20 numbered energy coins (`C1` – `C20`)**.

- **Round 1 – The Observation:** Enemies operate using traditional rule-based AI and A\* pathfinding while the game silently records your movement coordinates, velocity, cover proximity, and coin route at **8 Hz**.
- **Real PyTorch LSTM Training:** At the end of Round 1, a genuine 2-layer **PyTorch LSTM** trains asynchronously on your recorded sequences—comparing itself honestly against classical baselines on a chronological train/validation/test split.
- **Round 2 & 3+ – The Hunt & Adaptive Survival:** Your previous game's movement trail appears floating in **yellow** across the arena. Loaded LSTM weights predict your next movement direction, target coin, and map coordinates `(X, Z)` in real time—dispatching **Drones A–H** to guard your favorite coins and intercept your escape routes.

**The more you play, the more your enemies remember.**

---

## Screenshots

### Adaptive Combat & Spatial LSTM Interception
| Round 3 Hybrid AI (`Drone H` Guarding Warehouse Gate `C5`) | First-Person Tactical Soldier & Numbered Coin Tracking (`C16`) |
| :---: | :---: |
| ![Round 3 Adaptive Survival](documentation/screenshots/gameplay-hybrid-drone.jpg) | ![First-Person Soldier & Coins](documentation/screenshots/gameplay-coins-hud.jpg) |

### Real-Time PyTorch Training & AI Monitoring Dashboard
| Live PyTorch LSTM Training Curve (`v2`) | AI Telemetry & Baseline Comparison | 8-Drone (`A–H`) Interception Table |
| :---: | :---: | :---: |
| ![Live PyTorch Training](documentation/screenshots/lstm-training-live.jpg) | ![AI Monitoring Dashboard Metrics](documentation/screenshots/ai-dashboard-metrics.jpg) | ![8-Drone Assignments](documentation/screenshots/ai-dashboard-drones.jpg) |

---

## Key Features

- **Dark Cyber-Industrial 3D City (5 Zones):** Main Street, Industrial Warehouse, Combat Zone, Back Alleys, and Power Substation Yard with Poly Haven CC0 PBR textures, night sky dome shader, PCF soft shadows, and `UnrealBloomPass` post-processing.
- **First-Person Soldier Combat:** Responsive FPS controller with walk/sprint head-bob, recoil kick, holographic sight rifle viewmodel, tactical dodge roll (`C`), jump (`SPACE`), reload (`R`), muzzle flashes, tracers, and procedural Web Audio SFX.
- **20 Numbered Coins (`C1–C20`) & 8 Named Drones (`A–H`):**
  - `Drones A–D`: Fast **Scout** interceptors
  - `Drones E–F`: Tactical **Hunter** units
  - `Drones G–H`: Heavy armored **Guardians**
- **Multi-Task PyTorch LSTM:**
  - **Input (`15` features × `20` steps):** `(pos_x, pos_z)`, velocity `(move_x, move_z)`, scalar speed, direction vector, sprint/jump/dodge states, nearest enemy distance, nearest cover distance, nearest coin distance/index, and `dt`.
  - **Outputs (`12` steps / `~1.5s` ahead):** `9` movement classes, `20` coin destination classes (`C1–C20`), and continuous normalized map coordinates `(X, Z)`.
- **Floating Yellow Memory Trail:** Displays your previous round's path in glowing yellow in Round 2+ alongside a floating yellow target beacon at the LSTM's predicted coordinates.
- **Persistent SQLite AI Memory:** Saves sessions, rounds, movement telemetry, training runs, and live prediction accuracy across restarts—with a **Reset AI Memory** option in Settings.
- **100% Offline Windows PC Launcher:** Single-click batch launcher serves the compiled Vite bundle directly from FastAPI in a standalone desktop `--app` window.

---

## Technologies Used

| Layer | Technologies |
| --- | --- |
| **3D Rendering & Post-Processing** | Three.js, TypeScript, GLTFLoader, RGBELoader, EffectComposer, UnrealBloomPass |
| **Physics & Navigation** | Rapier3D (`@dimforge/rapier3d-compat` WASM KinematicCharacterController + Raycasting), Custom 2D A\* `NavGrid` |
| **Audio** | Web Audio API procedural sound synthesizer (gunfire, plasma bolts, footsteps, reload, explosions, wind drone) |
| **Deep Learning** | PyTorch (`nn.LSTM` 2-layer, `hidden_size=64`, `LayerNorm`, Adam, early stopping), NumPy, Pandas, Scikit-learn |
| **Backend & Persistence** | Python 3.10+, FastAPI, Uvicorn, Pydantic, SQLite (WAL mode) |
| **Visualization & Dashboard** | Chart.js (Training/Validation Loss, Baseline vs. LSTM Accuracy, Predicted vs. Actual, Round Performance, Pattern Frequency, 9×9 Confusion Matrix) |
| **Testing & Build** | Pytest, HTTPX TestClient, Vitest, Vite |

---

## Project Structure

```text
PROJECT-ECHO/
├── START_PROJECT_ECHO.bat        # 1-Click Offline Windows PC Game Launcher
├── ASSET_CREDITS.md              # Verified CC0 licenses & asset attributions
├── LSTM_EXPLANATION.md           # Plain-English Deep Learning guide
├── PROJECT_ARCHITECTURE.md       # System diagram & data flow
├── README.md
├── backend/
│   ├── main.py                   # FastAPI entrypoint (API + static offline bundle)
│   ├── requirements.txt
│   ├── api/
│   │   ├── routes.py             # REST endpoints & background training coordinator
│   │   └── schemas.py            # Pydantic validation schemas
│   ├── lstm/
│   │   ├── preprocessing.py      # 8 Hz feature matrix, 20-coin landmarks & sliding windows
│   │   ├── model.py              # Multi-task PyTorch EchoMovementLSTM
│   │   ├── train.py              # Adam, class weights, early stopping, .pt checkpoints
│   │   ├── evaluate.py           # Honest chronological baseline comparisons
│   │   └── predict.py            # Cached CPU inference & 8-Drone assignment
│   ├── database/
│   │   └── db.py                 # Persistent SQLite manager
│   ├── saved_models/             # Saved .pt weights & metadata JSON
│   └── tests/
│       └── test_lstm_and_api.py
└── frontend/
    ├── public/
    │   ├── models/               # CC0 Quaternius & Poly Haven 3D GLB/GLTF models
    │   ├── textures/             # CC0 Poly Haven 1K PBR texture maps
    │   └── hdri/                 # CC0 Poly Haven sky HDRI
    └── src/
        ├── game/GameEngine.ts
        ├── world/IndustrialCity.ts
        ├── world/NavGrid.ts
        ├── world/Coins.ts
        ├── player/PlayerController.ts
        ├── player/FirstPersonCamera.ts
        ├── enemies/EnemyRobot.ts
        ├── enemies/EnemyManager.ts
        ├── combat/CombatSystem.ts
        ├── physics/PhysicsWorld.ts
        ├── recording/MovementRecorder.ts
        ├── ai/BackendClient.ts
        ├── ui/UIManager.ts
        └── ui/DashboardModal.ts
```

---

## Quick Start (Windows)

### Prerequisites
- Windows 10 / 11
- Python 3.10+
- Node.js 20+ (only required once to build the frontend bundle or run dev mode)

### 1. Install Dependencies & Build Frontend
```powershell
pip install -r backend/requirements.txt
cd frontend
npm install
npm run build
cd ..
```

### 2. Launch Offline PC Mode (Recommended)
Double-click **`START_PROJECT_ECHO.bat`** (or run `.\START_PROJECT_ECHO.bat`).
- Starts the FastAPI + PyTorch server on `http://127.0.0.1:8000`
- Serves the compiled production game and opens a standalone desktop `--app` window with zero internet required.

### 3. Developer Split Mode (Optional)
Terminal 1:
```powershell
python backend/main.py
```
Terminal 2:
```powershell
cd frontend
npm run dev
```

---

## Controls

| Input | Action |
| --- | --- |
| `W` `A` `S` `D` | Move Forward / Left / Backward / Right |
| `SHIFT` | Sprint |
| `SPACE` | Jump |
| `C` or `CTRL` | Tactical Dodge Roll |
| `Mouse` / `Scroll` | First-Person Aim / Tactical FOV Zoom |
| `Left Click` | Shoot Assault Rifle |
| `R` | Reload Magazine |
| `TAB` | Toggle Live AI Monitoring Dashboard |
| `ESC` | Pause Menu |

---

## Running Automated Tests

**Backend (Pytest):**
```powershell
pytest backend/tests -v
```

**Frontend (Vitest + TypeScript):**
```powershell
cd frontend
npm test
npm run build
```

---

## License & Asset Credits

All 3D models, PBR textures, and HDRIs are verified **CC0 1.0 Public Domain** (Quaternius & Poly Haven). See [ASSET_CREDITS.md](ASSET_CREDITS.md) for full details.
