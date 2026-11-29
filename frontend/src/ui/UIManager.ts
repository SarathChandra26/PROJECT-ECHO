import { Chart } from "chart.js";
import type {
  GameSettings,
  HUDState,
  MetricsPayload,
  TrainingStatusResponse,
} from "../utils/types";
import { MOVEMENT_CLASSES } from "../utils/types";
import { DashboardModal } from "./DashboardModal";

export interface UICallbacks {
  onStartNewGame: () => void;
  onContinueGame: () => void;
  onResumeGame: () => void;
  onRestartRound: () => void;
  onNextRound: () => void;
  onRematch: () => void;
  onReturnMainMenu: () => void;
  onTrainNow: () => void;
  onOpenDashboard: () => Promise<MetricsPayload | null>;
  onResetAIMemory: () => Promise<boolean>;
  onSettingsChanged: (settings: GameSettings) => void;
}

export class UIManager {
  private root: HTMLElement;
  private dashboard = new DashboardModal();
  private trainingChart: Chart | null = null;

  private loadingEl!: HTMLElement;
  private mainMenuEl!: HTMLElement;
  private hudEl!: HTMLElement;
  private pauseEl!: HTMLElement;
  private trainingEl!: HTMLElement;
  private roundCompleteEl!: HTMLElement;
  private gameOverEl!: HTMLElement;
  private dashboardEl!: HTMLElement;
  private settingsEl!: HTMLElement;
  private controlsEl!: HTMLElement;
  private creditsEl!: HTMLElement;

  public settings: GameSettings = {
    mouseSensitivity: 0.45,
    masterVolume: 0.7,
    sfxVolume: 0.85,
    shadowsEnabled: true,
    aiDemoMode: "auto",
  };

  constructor(private cb: UICallbacks) {
    const el = document.getElementById("ui-root");
    if (!el) throw new Error("Missing #ui-root");
    this.root = el;
    this.buildDOM();
  }

  private buildDOM(): void {
    this.root.innerHTML = `
      <!-- LOADING SCREEN -->
      <div id="screen-loading" class="overlay-screen">
        <div class="menu-card">
          <div class="title-echo">PROJECT ECHO</div>
          <div class="subtitle-echo">THE ENEMY REMEMBERS // INITIALIZING ENGINE</div>
          <div class="progress-track"><div id="load-bar" class="progress-fill"></div></div>
          <div id="load-label" class="mono muted" style="font-size:0.82rem;">Loading 3D city & PyTorch AI bridge...</div>
        </div>
      </div>

      <!-- MAIN MENU -->
      <div id="screen-main" class="overlay-screen hidden">
        <div class="menu-card">
          <div class="title-echo">PROJECT ECHO</div>
          <div class="subtitle-echo">THE ENEMY REMEMBERS</div>
          <p class="muted" style="margin-bottom:18px; line-height:1.45;">
            Autonomous combat robots observe your movement patterns in Round 1, train a real
            <strong>PyTorch LSTM neural network</strong>, and adapt their aiming & interception in subsequent rounds.
          </p>
          <div id="menu-ai-pill" class="kpi-box" style="margin-bottom:16px;">
            <div class="kpi-label">Persistent AI Memory Status</div>
            <div id="menu-ai-status" class="kpi-val" style="font-size:0.95rem;">Checking backend...</div>
          </div>
          <div class="btn-stack">
            <button id="btn-new-game" class="btn btn-primary">START NEW GAME (ROUND 1)</button>
            <button id="btn-continue" class="btn">CONTINUE / NEXT ADAPTIVE ROUND</button>
            <button id="btn-records" class="btn">AI TRAINING RECORDS & DASHBOARD</button>
            <div class="btn-row">
              <button id="btn-settings" class="btn">SETTINGS</button>
              <button id="btn-controls" class="btn">CONTROLS</button>
            </div>
            <div class="btn-row">
              <button id="btn-credits" class="btn">ASSET CREDITS</button>
              <button id="btn-exit" class="btn btn-danger">EXIT</button>
            </div>
          </div>
        </div>
      </div>

      <!-- IN-GAME HUD -->
      <div id="hud" class="hidden">
        <div id="damage-vignette"></div>
        <div id="crosshair">
          <div class="ch-line ch-top"></div>
          <div class="ch-line ch-bottom"></div>
          <div class="ch-line ch-left"></div>
          <div class="ch-line ch-right"></div>
          <div class="ch-dot"></div>
        </div>
        <div id="hitmarker"></div>

        <div id="pointer-hint" class="pointer-banner">CLICK ARENA TO LOCK MOUSE · [TAB] AI DASHBOARD · [ESC] PAUSE</div>

        <div class="hud-top-left">
          <div class="hud-bar-label">
            <span id="hud-round-title" style="color:var(--accent);">ROUND 1 – THE OBSERVATION</span>
            <span id="hud-enemies" class="badge badge-red">8 DRONES</span>
          </div>
          <div class="hud-bar-label">
            <span>COINS COLLECTED</span>
            <span id="hud-coins" class="badge badge-amber">0 / 20</span>
          </div>
          <div class="hud-bar-label">
            <span>SURVIVAL TIME</span>
            <span id="hud-time" class="mono">00:00</span>
          </div>
          <div style="font-size:0.76rem;" class="muted">
            Collect 20 Coins or clear Drones · <span class="mono" style="color:#fff;">[TAB]</span> AI Monitor
          </div>
        </div>

        <div class="hud-top-right">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
            <span style="color:var(--accent); font-weight:700;">ECHO SPATIAL LSTM</span>
            <span id="hud-ai-badge" class="badge badge-amber">TRADITIONAL AI</span>
          </div>
          <div>BACKEND: <span id="hud-backend">CHECKING</span> · SAMPLES: <span id="hud-samples">0</span></div>
          <div>MAP (X, Z): <span id="hud-pos" style="color:#fff;">(0.0, 0.0)</span></div>
          <div>TARGET COIN: <span id="hud-coin-pred" style="color:#ffd166;">--</span></div>
          <div>DRONE GUARD: <span id="hud-drone-guard" style="color:var(--accent);">PATROL</span></div>
          <div>DIR: <span id="hud-observed">Stay</span> → <span id="hud-predicted" style="color:var(--accent);">--</span> (<span id="hud-conf">0%</span>) · ACC: <span id="hud-acc" style="color:var(--success);">N/A</span></div>
        </div>

        <div class="hud-bottom-left">
          <div class="hud-bar-label"><span>HEALTH</span><span id="hud-hp-val">100 / 100</span></div>
          <div class="bar-bg"><div id="hud-hp-bar" class="bar-hp" style="width:100%;"></div></div>
          <div class="hud-bar-label"><span>STAMINA (SPRINT / DODGE)</span><span id="hud-stam-val">100%</span></div>
          <div class="bar-bg" style="margin-bottom:0;"><div id="hud-stam-bar" class="bar-stamina" style="width:100%;"></div></div>
        </div>

        <div class="hud-bottom-right">
          <div id="hud-ammo" class="ammo-big">30 <span style="font-size:1rem; color:var(--muted);">/ 180</span></div>
          <div id="hud-reload" class="ammo-sub">ASSAULT RIFLE · READY</div>
        </div>
      </div>

      <!-- PAUSE MENU -->
      <div id="screen-pause" class="overlay-screen hidden">
        <div class="menu-card">
          <div class="title-echo" style="font-size:1.8rem;">MISSION PAUSED</div>
          <div class="subtitle-echo">SIMULATION SUSPENDED</div>
          <div class="btn-stack">
            <button id="pause-resume" class="btn btn-primary">RESUME</button>
            <button id="pause-dashboard" class="btn">AI MONITORING DASHBOARD</button>
            <button id="pause-restart" class="btn">RESTART ROUND</button>
            <button id="pause-settings" class="btn">SETTINGS</button>
            <button id="pause-main" class="btn btn-danger">RETURN TO MAIN MENU</button>
          </div>
        </div>
      </div>

      <!-- AI TRAINING SCREEN -->
      <div id="screen-training" class="overlay-screen hidden">
        <div class="menu-card wide-card" style="max-width:780px;">
          <div class="title-echo" style="font-size:1.7rem;">PYTORCH LSTM TRAINING</div>
          <div class="subtitle-echo">NEURAL PATTERN EXTRACTION IN PROGRESS</div>
          <div class="kpi-grid">
            <div class="kpi-box"><div class="kpi-label">Status</div><div id="tr-status" class="kpi-val">IDLE</div></div>
            <div class="kpi-box"><div class="kpi-label">Dataset Size</div><div id="tr-samples" class="kpi-val">0</div></div>
            <div class="kpi-box"><div class="kpi-label">Sequences (W=20)</div><div id="tr-seqs" class="kpi-val">0</div></div>
            <div class="kpi-box"><div class="kpi-label">Epoch</div><div id="tr-epoch" class="kpi-val">0 / 0</div></div>
            <div class="kpi-box"><div class="kpi-label">Train Loss</div><div id="tr-tloss" class="kpi-val">--</div></div>
            <div class="kpi-box"><div class="kpi-label">Val Loss</div><div id="tr-vloss" class="kpi-val">--</div></div>
          </div>
          <div class="chart-card" style="height:240px; margin-bottom:14px;">
            <div class="chart-title">Live Training & Validation Loss</div>
            <div class="chart-wrap"><canvas id="tr-live-chart"></canvas></div>
          </div>
          <p id="tr-msg" class="mono muted" style="margin-bottom:14px;">Preparing sequences...</p>
          <div class="btn-row">
            <button id="tr-retry" class="btn hidden">RETRY CONNECTION &amp; TRAIN</button>
            <button id="tr-proceed" class="btn btn-primary" disabled>PROCEED TO NEXT ROUND</button>
            <button id="tr-dashboard" class="btn">OPEN FULL AI ANALYSIS</button>
          </div>
        </div>
      </div>

      <!-- ROUND COMPLETE SCREEN -->
      <div id="screen-round-complete" class="overlay-screen hidden">
        <div class="menu-card" style="max-width:650px;">
          <div class="title-echo" style="font-size:1.85rem; color:var(--success);">ROUND COMPLETE</div>
          <div id="rc-subtitle" class="subtitle-echo">SECTOR CLEARED</div>
          <div id="rc-stats" class="kpi-grid"></div>
          <p id="rc-note" class="muted" style="margin-bottom:16px;"></p>
          <div class="btn-stack">
            <button id="rc-train-next" class="btn btn-primary">TRAIN LSTM & LAUNCH NEXT ROUND</button>
            <button id="rc-rematch" class="btn">REMATCH (KEEP TRAINED MODEL)</button>
            <button id="rc-dashboard" class="btn">VIEW AI DASHBOARD</button>
            <button id="rc-main" class="btn">MAIN MENU</button>
          </div>
        </div>
      </div>

      <!-- GAME OVER SCREEN -->
      <div id="screen-gameover" class="overlay-screen hidden">
        <div class="menu-card" style="max-width:650px;">
          <div class="title-echo" style="font-size:1.95rem; color:var(--danger);">SURVIVOR ELIMINATED</div>
          <div id="go-subtitle" class="subtitle-echo">THE ROBOTS ADAPTED</div>
          <div id="go-stats" class="kpi-grid"></div>
          <div class="btn-stack">
            <button id="go-rematch" class="btn btn-primary">REMATCH (RETAIN AI MEMORY)</button>
            <button id="go-train-rematch" class="btn">TRAIN LSTM ON THIS RUN</button>
            <button id="go-analysis" class="btn">VIEW AI ANALYSIS</button>
            <button id="go-main" class="btn">MAIN MENU</button>
          </div>
        </div>
      </div>

      <!-- AI MONITORING DASHBOARD -->
      <div id="screen-dashboard" class="overlay-screen hidden">
        <div class="menu-card wide-card">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <div>
              <div class="title-echo" style="font-size:1.6rem;">AI MONITORING DASHBOARD</div>
              <div class="subtitle-echo" style="margin-bottom:0;">REAL-TIME PYTORCH LSTM & BASELINE TELEMETRY</div>
            </div>
            <button id="dash-close" class="btn" style="padding:8px 16px;">CLOSE</button>
          </div>
          <div id="dash-body"></div>
        </div>
      </div>

      <!-- SETTINGS MODAL -->
      <div id="screen-settings" class="overlay-screen hidden">
        <div class="menu-card">
          <div class="title-echo" style="font-size:1.6rem;">SETTINGS & AI CONTROLS</div>
          <div class="subtitle-echo">CUSTOMIZE SIMULATION & DEMONSTRATION MODE</div>
          <div class="form-row">
            <label for="set-sens">Mouse Sensitivity</label>
            <input id="set-sens" type="range" min="0.1" max="1.0" step="0.05" value="0.45" />
          </div>
          <div class="form-row">
            <label for="set-mvol">Master Audio Volume</label>
            <input id="set-mvol" type="range" min="0" max="1" step="0.05" value="0.7" />
          </div>
          <div class="form-row">
            <label for="set-svol">SFX Volume</label>
            <input id="set-svol" type="range" min="0" max="1" step="0.05" value="0.85" />
          </div>
          <div class="form-row">
            <label for="set-aimode">Enemy AI Comparison Mode</label>
            <select id="set-aimode">
              <option value="auto">Auto (R1 Traditional → R2 LSTM → R3 Hybrid)</option>
              <option value="traditional">Force Traditional AI (Predefined Rules)</option>
              <option value="lstm">Force LSTM AI (Trained Model Predictions)</option>
              <option value="hybrid">Force Hybrid AI (Tracking + LSTM)</option>
            </select>
          </div>
          <div class="form-row">
            <label for="set-shadows">Dynamic Shadows</label>
            <select id="set-shadows">
              <option value="on">Enabled</option>
              <option value="off">Performance (Off)</option>
            </select>
          </div>
          <div style="margin-top:18px;" class="btn-stack">
            <button id="set-reset-ai" class="btn btn-danger">RESET AI MEMORY (DELETE WEIGHTS & DB)</button>
            <button id="set-close" class="btn btn-primary">SAVE & CLOSE</button>
          </div>
        </div>
      </div>

      <!-- CONTROLS MODAL -->
      <div id="screen-controls" class="overlay-screen hidden">
        <div class="menu-card">
          <div class="title-echo" style="font-size:1.6rem;">CONTROLS</div>
          <div class="subtitle-echo">TACTICAL SURVIVOR INPUTS</div>
          <table class="data-table">
            <tbody>
              <tr><td>W / A / S / D</td><td>Move Forward / Left / Backward / Right</td></tr>
              <tr><td>SHIFT</td><td>Sprint</td></tr>
              <tr><td>SPACE</td><td>Jump</td></tr>
              <tr><td>C or CTRL</td><td>Tactical Dodge Roll (Invulnerability Window)</td></tr>
              <tr><td>MOUSE / SCROLL</td><td>Aim Camera / Adjust Third-Person Zoom</td></tr>
              <tr><td>LEFT CLICK</td><td>Fire Assault Rifle</td></tr>
              <tr><td>R</td><td>Reload Magazine</td></tr>
              <tr><td>TAB</td><td>Toggle Live AI Monitoring Dashboard</td></tr>
              <tr><td>ESC</td><td>Pause Simulation</td></tr>
            </tbody>
          </table>
          <button id="ctrl-close" class="btn btn-primary" style="width:100%; margin-top:16px;">BACK</button>
        </div>
      </div>

      <!-- CREDITS MODAL -->
      <div id="screen-credits" class="overlay-screen hidden">
        <div class="menu-card" style="max-width:640px;">
          <div class="title-echo" style="font-size:1.6rem;">ASSET CREDITS (CC0)</div>
          <div class="subtitle-echo">VERIFIED FREE & OPEN-SOURCE LICENSES</div>
          <ul style="list-style:none; display:flex; flex-direction:column; gap:8px; font-size:0.92rem; line-height:1.4;">
            <li><strong>3D Characters, Robots, Weapons & City Buildings:</strong> Quaternius (Cyberpunk Game Kit, Sci-Fi Modular Guns, Buildings Pack 2, Street Pack) — <em>CC0 1.0 Public Domain</em>.</li>
            <li><strong>PBR Textures, HDRI Sky & Industrial Props:</strong> Poly Haven (asphalt_floor, brushed_concrete, rust_coarse_01, corrugated_iron, brick_wall_02, belfast_sunset_puresky, Barrel_01/02, ammo_box) — <em>CC0 1.0 Public Domain</em>.</li>
            <li><strong>Engines & ML Stack:</strong> Three.js (MIT), Rapier3D (Apache-2.0), Chart.js (MIT), FastAPI (MIT), PyTorch (BSD-3-Clause), Scikit-learn (BSD-3-Clause).</li>
            <li><strong>Audio:</strong> Procedural Web Audio API synthesizer built specifically for PROJECT ECHO.</li>
          </ul>
          <button id="cred-close" class="btn btn-primary" style="width:100%; margin-top:18px;">BACK</button>
        </div>
      </div>
    `;

    this.loadingEl = document.getElementById("screen-loading")!;
    this.mainMenuEl = document.getElementById("screen-main")!;
    this.hudEl = document.getElementById("hud")!;
    this.pauseEl = document.getElementById("screen-pause")!;
    this.trainingEl = document.getElementById("screen-training")!;
    this.roundCompleteEl = document.getElementById("screen-round-complete")!;
    this.gameOverEl = document.getElementById("screen-gameover")!;
    this.dashboardEl = document.getElementById("screen-dashboard")!;
    this.settingsEl = document.getElementById("screen-settings")!;
    this.controlsEl = document.getElementById("screen-controls")!;
    this.creditsEl = document.getElementById("screen-credits")!;

    this.bindEvents();
  }

  private bindEvents(): void {
    document.getElementById("btn-new-game")!.onclick = () => this.cb.onStartNewGame();
    document.getElementById("btn-continue")!.onclick = () => this.cb.onContinueGame();
    document.getElementById("btn-records")!.onclick = () => void this.openDashboard(1, "Stay", "--", 0);
    document.getElementById("btn-settings")!.onclick = () => this.settingsEl.classList.remove("hidden");
    document.getElementById("btn-controls")!.onclick = () => this.controlsEl.classList.remove("hidden");
    document.getElementById("btn-credits")!.onclick = () => this.creditsEl.classList.remove("hidden");
    document.getElementById("btn-exit")!.onclick = () => {
      window.close();
      alert("You can close the PROJECT ECHO window or stop the local launcher.");
    };

    document.getElementById("pause-resume")!.onclick = () => this.cb.onResumeGame();
    document.getElementById("pause-dashboard")!.onclick = () => void this.openDashboard(1, "Stay", "--", 0);
    document.getElementById("pause-restart")!.onclick = () => this.cb.onRestartRound();
    document.getElementById("pause-settings")!.onclick = () => this.settingsEl.classList.remove("hidden");
    document.getElementById("pause-main")!.onclick = () => this.cb.onReturnMainMenu();

    document.getElementById("tr-retry")!.onclick = () => this.cb.onTrainNow();
    document.getElementById("tr-proceed")!.onclick = () => this.cb.onNextRound();
    document.getElementById("tr-dashboard")!.onclick = () => void this.openDashboard(1, "Stay", "--", 0);

    document.getElementById("rc-train-next")!.onclick = () => this.cb.onTrainNow();
    document.getElementById("rc-rematch")!.onclick = () => this.cb.onRematch();
    document.getElementById("rc-dashboard")!.onclick = () => void this.openDashboard(1, "Stay", "--", 0);
    document.getElementById("rc-main")!.onclick = () => this.cb.onReturnMainMenu();

    document.getElementById("go-rematch")!.onclick = () => this.cb.onRematch();
    document.getElementById("go-train-rematch")!.onclick = () => this.cb.onTrainNow();
    document.getElementById("go-analysis")!.onclick = () => void this.openDashboard(1, "Stay", "--", 0);
    document.getElementById("go-main")!.onclick = () => this.cb.onReturnMainMenu();

    document.getElementById("dash-close")!.onclick = () => {
      this.dashboardEl.classList.add("hidden");
      this.dashboard.destroyCharts();
    };
    document.getElementById("ctrl-close")!.onclick = () => this.controlsEl.classList.add("hidden");
    document.getElementById("cred-close")!.onclick = () => this.creditsEl.classList.add("hidden");

    document.getElementById("set-close")!.onclick = () => {
      this.settings.mouseSensitivity = Number((document.getElementById("set-sens") as HTMLInputElement).value);
      this.settings.masterVolume = Number((document.getElementById("set-mvol") as HTMLInputElement).value);
      this.settings.sfxVolume = Number((document.getElementById("set-svol") as HTMLInputElement).value);
      this.settings.aiDemoMode = (document.getElementById("set-aimode") as HTMLSelectElement).value as GameSettings["aiDemoMode"];
      this.settings.shadowsEnabled = (document.getElementById("set-shadows") as HTMLSelectElement).value === "on";
      this.cb.onSettingsChanged({ ...this.settings });
      this.settingsEl.classList.add("hidden");
    };

    document.getElementById("set-reset-ai")!.onclick = async () => {
      const btn = document.getElementById("set-reset-ai") as HTMLButtonElement;
      btn.disabled = true;
      btn.textContent = "RESETTING AI MEMORY...";
      const ok = await this.cb.onResetAIMemory();
      btn.disabled = false;
      btn.textContent = ok ? "AI MEMORY WIPED (RELOAD COMPLETE)" : "BACKEND OFFLINE - CANNOT RESET";
      window.setTimeout(() => {
        btn.textContent = "RESET AI MEMORY (DELETE WEIGHTS & DB)";
      }, 2200);
    };
  }

  public setLoadingProgress(progress: number, label: string): void {
    const bar = document.getElementById("load-bar");
    const lbl = document.getElementById("load-label");
    if (bar) bar.style.width = `${Math.round(progress * 100)}%`;
    if (lbl) lbl.textContent = label;
  }

  public hideLoading(): void {
    this.loadingEl.classList.add("hidden");
  }

  public showMainMenu(connected: boolean, modelLoaded: boolean, modelVersion: number): void {
    this.hideAllOverlays();
    this.hudEl.classList.add("hidden");
    this.mainMenuEl.classList.remove("hidden");

    const statusEl = document.getElementById("menu-ai-status")!;
    if (!connected) {
      statusEl.innerHTML = `<span style="color:var(--accent-warm);">OFFLINE FALLBACK MODE</span> (Start Python backend for LSTM)`;
    } else if (modelLoaded) {
      statusEl.innerHTML = `<span style="color:var(--success);">LSTM WEIGHTS v${modelVersion} LOADED</span> · Persistent Memory Active`;
    } else {
      statusEl.innerHTML = `<span style="color:var(--accent);">NO TRAINED MODEL YET</span> · Play Round 1 to Observe`;
    }

    const contBtn = document.getElementById("btn-continue") as HTMLButtonElement;
    contBtn.disabled = !modelLoaded;
  }

  public showHUD(): void {
    this.hideAllOverlays();
    this.hudEl.classList.remove("hidden");
  }

  public showPause(): void {
    this.pauseEl.classList.remove("hidden");
  }

  public hidePause(): void {
    this.pauseEl.classList.add("hidden");
  }

  public showTrainingScreen(): void {
    this.hideAllOverlays();
    this.trainingEl.classList.remove("hidden");
    (document.getElementById("tr-proceed") as HTMLButtonElement).disabled = true;
    this.trainingChart?.destroy();
    const canvas = document.getElementById("tr-live-chart") as HTMLCanvasElement;
    this.trainingChart = new Chart(canvas, {
      type: "line",
      data: {
        labels: [],
        datasets: [
          { label: "Train Loss", data: [], borderColor: "#00e5ff", tension: 0.25 },
          { label: "Validation Loss", data: [], borderColor: "#ff9f1c", tension: 0.25 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" } },
        },
      },
    });
  }

  public updateTrainingProgress(st: TrainingStatusResponse | null): void {
    const retryBtn = document.getElementById("tr-retry") as HTMLButtonElement;
    if (!st) {
      document.getElementById("tr-status")!.textContent = "OFFLINE";
      document.getElementById("tr-msg")!.innerHTML =
        `Backend unreachable at <code>127.0.0.1:8000</code>. Start it with <code>START_PROJECT_ECHO.bat</code> or <code>python backend/main.py</code>, then click <strong>RETRY CONNECTION &amp; TRAIN</strong> (your Round 1 samples are still buffered!).`;
      retryBtn.classList.remove("hidden");
      (document.getElementById("tr-proceed") as HTMLButtonElement).disabled = false;
      return;
    }

    retryBtn.classList.add("hidden");
    document.getElementById("tr-status")!.textContent = st.status.toUpperCase();
    document.getElementById("tr-samples")!.textContent = `${st.dataset_size}`;
    document.getElementById("tr-seqs")!.textContent = `${st.num_sequences}`;
    document.getElementById("tr-epoch")!.textContent = `${st.current_epoch} / ${st.total_epochs}`;
    document.getElementById("tr-tloss")!.textContent = st.train_loss !== null ? st.train_loss.toFixed(4) : "--";
    document.getElementById("tr-vloss")!.textContent = st.val_loss !== null ? st.val_loss.toFixed(4) : "--";
    document.getElementById("tr-msg")!.textContent = st.message;

    if (this.trainingChart && st.history.length > 0) {
      this.trainingChart.data.labels = st.history.map((h) => `E${h.epoch}`);
      this.trainingChart.data.datasets[0].data = st.history.map((h) => h.train_loss);
      this.trainingChart.data.datasets[1].data = st.history.map((h) => h.val_loss);
      this.trainingChart.update();
    }

    if (st.status === "completed" || st.status === "insufficient_data" || st.status === "failed") {
      (document.getElementById("tr-proceed") as HTMLButtonElement).disabled = false;
    }
  }

  public showRoundComplete(hud: HUDState, classCounts: number[]): void {
    this.hideAllOverlays();
    this.roundCompleteEl.classList.remove("hidden");
    document.getElementById("rc-subtitle")!.textContent = `${hud.roundTitle} CLEARED`;

    const dominantIdx = classCounts.indexOf(Math.max(...classCounts));
    document.getElementById("rc-stats")!.innerHTML = `
      <div class="kpi-box"><div class="kpi-label">Survival Time</div><div class="kpi-val">${hud.survivalTimeSec.toFixed(1)}s</div></div>
      <div class="kpi-box"><div class="kpi-label">Enemies Defeated</div><div class="kpi-val">${hud.enemiesDefeated} / ${hud.enemiesTotal}</div></div>
      <div class="kpi-box"><div class="kpi-label">Samples Recorded</div><div class="kpi-val">${hud.samplesCollected}</div></div>
      <div class="kpi-box"><div class="kpi-label">Top Pattern</div><div class="kpi-val">${MOVEMENT_CLASSES[dominantIdx] ?? "Stay"}</div></div>
      <div class="kpi-box"><div class="kpi-label">Live AI Accuracy</div><div class="kpi-val">${hud.evaluatedPredictions > 0 ? `${(hud.liveAccuracy * 100).toFixed(1)}%` : "R1 Observe"}</div></div>
    `;
    document.getElementById("rc-note")!.textContent =
      hud.roundNumber === 1
        ? "Round 1 observation complete. Train the PyTorch LSTM now so robots learn your movement habits for Round 2."
        : "Additional combat patterns captured. Retrain/update the LSTM to sharpen enemy interception in the next round.";
  }

  public showGameOver(hud: HUDState): void {
    this.hideAllOverlays();
    this.gameOverEl.classList.remove("hidden");
    document.getElementById("go-subtitle")!.textContent = `FELL IN ${hud.roundTitle}`;
    document.getElementById("go-stats")!.innerHTML = `
      <div class="kpi-box"><div class="kpi-label">Survival Time</div><div class="kpi-val">${hud.survivalTimeSec.toFixed(1)}s</div></div>
      <div class="kpi-box"><div class="kpi-label">Enemies Defeated</div><div class="kpi-val">${hud.enemiesDefeated} / ${hud.enemiesTotal}</div></div>
      <div class="kpi-box"><div class="kpi-label">Samples Captured</div><div class="kpi-val">${hud.samplesCollected}</div></div>
      <div class="kpi-box"><div class="kpi-label">Live AI Accuracy</div><div class="kpi-val">${hud.evaluatedPredictions > 0 ? `${(hud.liveAccuracy * 100).toFixed(1)}%` : "N/A"}</div></div>
    `;
  }

  public async openDashboard(
    currentRound: number,
    lastObserved: string,
    lastPredicted: string,
    lastConf: number
  ): Promise<void> {
    this.dashboardEl.classList.remove("hidden");
    document.getElementById("dash-body")!.innerHTML = `<p class="mono">Fetching real-time SQLite & PyTorch metrics...</p>`;
    const metrics = await this.cb.onOpenDashboard();
    this.dashboard.render(
      document.getElementById("dash-body")!,
      metrics,
      currentRound,
      lastObserved,
      lastPredicted,
      lastConf
    );
  }

  public isDashboardOpen(): boolean {
    return !this.dashboardEl.classList.contains("hidden");
  }

  public closeDashboard(): void {
    this.dashboardEl.classList.add("hidden");
    this.dashboard.destroyCharts();
  }

  public updateHUD(state: HUDState, pointerLocked: boolean): void {
    document.getElementById("hud-round-title")!.textContent = `ROUND ${state.roundNumber} – ${state.roundTitle}`;
    document.getElementById("hud-enemies")!.textContent = `${state.enemiesAlive} / ${state.enemiesTotal} DRONES`;
    document.getElementById("hud-coins")!.textContent = `${state.coinsCollected} / ${state.coinsTotal}`;

    const mins = Math.floor(state.survivalTimeSec / 60);
    const secs = Math.floor(state.survivalTimeSec % 60);
    document.getElementById("hud-time")!.textContent = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;

    const hpPct = Math.max(0, (state.health / state.maxHealth) * 100);
    document.getElementById("hud-hp-val")!.textContent = `${Math.ceil(state.health)} / ${state.maxHealth}`;
    (document.getElementById("hud-hp-bar") as HTMLElement).style.width = `${hpPct}%`;

    const stPct = Math.max(0, (state.stamina / state.maxStamina) * 100);
    document.getElementById("hud-stam-val")!.textContent = `${Math.round(stPct)}%`;
    (document.getElementById("hud-stam-bar") as HTMLElement).style.width = `${stPct}%`;

    document.getElementById("hud-ammo")!.innerHTML = `${state.ammo} <span style="font-size:1rem; color:var(--muted);">/ ${state.reserveAmmo}</span>`;
    document.getElementById("hud-reload")!.textContent = state.isReloading
      ? "RELOADING..."
      : state.ammo === 0
      ? "PRESS [R] TO RELOAD"
      : "ASSAULT RIFLE · READY";

    const badge = document.getElementById("hud-ai-badge")!;
    if (state.aiMode === "traditional") {
      badge.className = "badge badge-amber";
      badge.textContent = "TRADITIONAL AI";
    } else if (state.aiMode === "lstm") {
      badge.className = "badge badge-cyan";
      badge.textContent = `LSTM v${state.modelVersion} HUNT`;
    } else {
      badge.className = "badge badge-green";
      badge.textContent = `HYBRID v${state.modelVersion}`;
    }

    document.getElementById("hud-backend")!.textContent = state.backendConnected ? "ONLINE" : "FALLBACK";
    document.getElementById("hud-samples")!.textContent = `${state.samplesCollected}`;
    document.getElementById("hud-pos")!.textContent = `(${state.playerPosX.toFixed(1)}, ${state.playerPosZ.toFixed(1)})`;
    document.getElementById("hud-coin-pred")!.textContent =
      state.modelLoaded && state.predictedCoinId > 0
        ? `C${state.predictedCoinId} ${state.predictedCoinName} (${Math.round(state.coinConfidence * 100)}%)`
        : "OBSERVING ROUTE";
    document.getElementById("hud-drone-guard")!.textContent = state.droneGuardSummary;
    document.getElementById("hud-observed")!.textContent = state.lastObservedLabel;
    document.getElementById("hud-predicted")!.textContent = state.modelLoaded ? state.predictedLabel : "NOT TRAINED";
    document.getElementById("hud-conf")!.textContent = `${Math.round(state.predictionConfidence * 100)}%`;
    document.getElementById("hud-acc")!.textContent =
      state.evaluatedPredictions > 0
        ? `${(state.liveAccuracy * 100).toFixed(1)}%`
        : "N/A";

    (document.getElementById("hitmarker") as HTMLElement).style.opacity = state.hitMarkerTimer > 0 ? "1" : "0";
    (document.getElementById("damage-vignette") as HTMLElement).style.opacity = state.damageFlashTimer > 0 ? "1" : "0";
    document.getElementById("pointer-hint")!.classList.toggle("hidden", pointerLocked);
  }

  private hideAllOverlays(): void {
    this.mainMenuEl.classList.add("hidden");
    this.pauseEl.classList.add("hidden");
    this.trainingEl.classList.add("hidden");
    this.roundCompleteEl.classList.add("hidden");
    this.gameOverEl.classList.add("hidden");
    this.dashboardEl.classList.add("hidden");
    this.settingsEl.classList.add("hidden");
    this.controlsEl.classList.add("hidden");
    this.creditsEl.classList.add("hidden");
  }
}
