# LSTM EXPLANATION — HOW THE ENEMY LEARNS IN PROJECT ECHO

## 1. What Is an LSTM?
**LSTM** stands for **Long Short-Term Memory**. It is a specialized Recurrent Neural Network (RNN) architecture designed to learn patterns across **sequences of events over time**.

In normal neural networks (like a standard feedforward MLP), every input frame is processed independently—the network has no memory of what happened half a second ago. In contrast, an LSTM maintains an internal memory state across timesteps, allowing it to recognize multi-step habits such as:
- *"Player sprints forward for 1.5 seconds, strafes left when an enemy gets within 12 meters, then rolls right."*

---

## 2. Why Do We Need an LSTM in This Game?
Human players are creatures of habit. During combat, a player rarely moves completely randomly:
- When engaging a Hunter robot, you might alternate `Left → Right → Left` strafes.
- When turning a warehouse corner, you might `Forward → Forward-left → Dodge`.

A single snapshot (`pos_x`, `velocity`) cannot tell an enemy which way you will dodge next. Only by looking at your **last 20 movement steps (~2.5 seconds at 8 samples/second)** can the AI detect your rhythm and anticipate your next direction.

---

## 3. What Is Sequential Data?
Sequential data is an ordered list of observations indexed by time:

```text
Step t-19  ->  Step t-18  ->  ...  ->  Step t   ===>   Predict Action at Step t+1
```

In **PROJECT ECHO**, each timestep records 13 numerical features:
- Player position (`pos_x`, `pos_z`)
- World movement velocity (`move_x`, `move_z`, scalar `velocity`)
- Encoded movement direction vector (`dir_x`, `dir_z`)
- Action states (`sprint_state`, `jump_state`, `dodge_state`)
- Tactical context (`nearest_enemy_dist`, `nearest_cover_dist`)
- Time interval (`dt_sec`)

The target label for window `[t-19 .. t]` is strictly the **next** discrete movement class at `t + 1` among 9 classes:
`Forward, Backward, Left, Right, Forward-left, Forward-right, Backward-left, Backward-right, Stay`.

---

## 4. The Three Gates, Cell State, and Hidden State
Inside each LSTM cell at timestep $t$, information flows through two memory pathways regulated by three learned sigmoid gates:

1. **Cell State ($C_t$) — Long-Term Conveyor Belt:**
   Carries persistent sequence context across many timesteps (e.g., *"the player has been circling clockwise around cover"*).
2. **Hidden State ($h_t$) — Short-Term Working Memory:**
   Represents the current encoded summary passed to the next step and to the final classification head.
3. **Forget Gate ($f_t$):**
   Decides what outdated context in $C_{t-1}$ should be erased (e.g., discarding an old sprint after the player stops behind a container).
4. **Input Gate ($i_t$):**
   Decides which new observations at timestep $t$ (such as a sudden dodge roll or close enemy distance) should be written into the cell state.
5. **Output Gate ($o_t$):**
   Decides how much of the updated cell state $C_t$ should be exposed in the hidden state $h_t$.

---

## 5. How the Game Collects Data
- While you play **Round 1 (The Observation)**, `MovementRecorder.ts` samples gameplay state at **8 Hz** (`125 ms` intervals).
- Samples are buffered and asynchronously sent in batches to `POST /gameplay/record` and stored in **SQLite** (`backend/database/echo_ai.db`).
- Crucially, **future information is never leaked** into the input window: sequences never cross round or session boundaries, and standardization (`mean` and `std`) is computed exclusively on the chronological training split.

---

## 6. How the LSTM Trains
At the end of Round 1 (or any round via the Training Screen):
1. Recorded samples are sliced into sliding windows of length `20`.
2. Windows are split **chronologically** (`70%` train, `15%` validation, `15%` held-out test) to mirror real-time gameplay where the past predicts the future.
3. A 2-layer PyTorch LSTM (`hidden_size = 64`, `dropout = 0.2`, `LayerNorm`, fully connected 9-class head) trains with **Adam** and **class-balanced Cross-Entropy Loss**, using early stopping on validation loss.
4. On the identical chronological test split, the LSTM is honestly evaluated against two baselines:
   - **Baseline A:** Most Frequent Previous Movement in the window.
   - **Baseline B:** Rule-Based velocity & counter-strafe heuristic.
5. Model weights, scaler parameters, config, and version metadata are saved to `backend/saved_models/echo_lstm_latest.pt` and logged in SQLite.

---

## 7. How Enemies Use the Predictions
During **Round 2 (The Hunt)** and **Round 3 (Adaptive Survival)**:
- Every `~350 ms` (~3 Hz, never blocking the 60 FPS render loop), the frontend sends the latest 20 movement steps to `POST /prediction`.
- The cached PyTorch model returns a 9-class probability distribution and confidence score.
- If `confidence >= 0.34`, Scout, Hunter, and Guardian robots project the predicted direction into a 3D interception point:
  - **Positioning:** A* NavGrid pathfinding routes toward the predicted intercept spot instead of lagging behind the player's old position.
  - **Aiming:** Projectile lead-aiming shifts toward where the player is predicted to step next (with a 180 ms reaction buffer and natural spread so shots remain fair and dodgeable).
- If confidence is low or the backend is offline, enemies seamlessly fall back to **Traditional AI**.

---

## 8. Traditional AI vs. LSTM AI
| Aspect | Traditional AI (Round 1) | LSTM AI (Round 2) | Hybrid AI (Round 3+) |
| --- | --- | --- | --- |
| **Input** | Current player `(x, z)` only | Last 20 timesteps (`2.5s` sequence) | Current tactical LOS + LSTM sequence |
| **Aiming** | Aims where player *is* right now | Leads aim toward predicted next direction | Confidence-weighted lead + spread control |
| **Movement** | Direct A* pursuit | Intercepts predicted trajectory | Tactical flanking + adaptive interception |
| **Memory** | Stateless (forgets every round) | Persistent SQLite + PyTorch weights | Continually fine-tunes on new rounds |

---

## 9. Limitations
- **Cold Start:** In Round 1 or right after Reset AI Memory, at least 40 sequences (~60 samples / ~8 seconds of movement) are required before training can generalize.
- **Strategy Adaptation:** If a player radically changes their playstyle (e.g., stops strafing and begins erratic backwards jumping), accuracy temporarily drops until the model retrains on the new round's data—which is literally the core gameplay hook of *PROJECT ECHO*.
- **CPU Inference Latency Budget:** Predictions are run at ~3 Hz asynchronously so rendering never stutters on standard Windows laptops/PCs.
