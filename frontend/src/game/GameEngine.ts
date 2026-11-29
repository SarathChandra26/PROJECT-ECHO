import * as THREE from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { BackendClient } from "../ai/BackendClient";
import { CombatSystem } from "../combat/CombatSystem";
import { EnemyManager } from "../enemies/EnemyManager";
import { PhysicsWorld } from "../physics/PhysicsWorld";
import { FirstPersonCamera } from "../player/FirstPersonCamera";
import { PlayerController } from "../player/PlayerController";
import { MovementRecorder } from "../recording/MovementRecorder";
import { UIManager } from "../ui/UIManager";
import { AssetManager } from "../utils/assets";
import { soundEngine } from "../utils/audio";
import {
  MOVEMENT_CLASSES,
  type AIMode,
  type DroneAssignment,
  type HUDState,
  type PredictionResult,
} from "../utils/types";
import { CoinManager } from "../world/Coins";
import { buildIndustrialCity, type WorldBuildResult } from "../world/IndustrialCity";
import { NavGrid } from "../world/NavGrid";

type GamePhase = "loading" | "menu" | "playing" | "paused" | "training" | "round_complete" | "gameover";

export class GameEngine {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private composer: EffectComposer;
  private bloomPass: UnrealBloomPass;
  private scene: THREE.Scene;
  private assets = new AssetManager();
  private physics = new PhysicsWorld();
  private cameraCtrl: FirstPersonCamera;
  private world!: WorldBuildResult;
  private navGrid!: NavGrid;
  private player!: PlayerController;
  private combat!: CombatSystem;
  private enemyMgr!: EnemyManager;
  private coins!: CoinManager;
  private recorder = new MovementRecorder();
  private backend = new BackendClient();
  private ui: UIManager;

  private phase: GamePhase = "loading";
  private sessionId = `echo-${Date.now().toString(36)}`;
  private currentRoundId: number | undefined;
  private roundNumber = 1;
  private survivalTimeSec = 0;
  private pointerLocked = false;
  private mouseDown = false;
  private damageFlashTimer = 0;
  private prevHealth = 100;

  private uploadTimer = 0;
  private predictTimer = 0;
  private metricsTimer = 0;
  private reconnectTimer = 0;
  private trainingPollTimer: number | null = null;
  private lastPrediction: PredictionResult | null = null;
  private activeDroneAssignments: DroneAssignment[] = [];
  private liveAccuracy = 0;
  private evaluatedPredictions = 0;
  private lastFrameMs = performance.now();

  constructor() {
    const canvas = document.getElementById("game-canvas") as HTMLCanvasElement | null;
    if (!canvas) throw new Error("Missing #game-canvas");
    this.canvas = canvas;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2.0));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;

    this.scene = new THREE.Scene();
    this.cameraCtrl = new FirstPersonCamera(window.innerWidth / window.innerHeight);
    this.scene.add(this.cameraCtrl.camera);

    // High-graphics post-processing pipeline (Render -> Subtle Bloom -> Output)
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.cameraCtrl.camera));
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(window.innerWidth, window.innerHeight),
      0.42,
      0.35,
      0.8
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.ui = new UIManager({
      onStartNewGame: () => void this.startRound(1, true),
      onContinueGame: () => void this.startRound(Math.max(2, this.roundNumber), false),
      onResumeGame: () => this.resumeGame(),
      onRestartRound: () => void this.startRound(this.roundNumber, false),
      onNextRound: () => void this.startRound(this.roundNumber + 1, false),
      onRematch: () => void this.startRound(this.roundNumber, false),
      onReturnMainMenu: () => this.returnToMainMenu(),
      onTrainNow: () => void this.beginTrainingFlow(),
      onOpenDashboard: () => this.backend.getMetrics(this.sessionId),
      onResetAIMemory: async () => {
        const ok = await this.backend.resetAIMemory();
        if (ok) {
          this.roundNumber = 1;
          this.lastPrediction = null;
          this.liveAccuracy = 0;
          this.evaluatedPredictions = 0;
        }
        return ok;
      },
      onSettingsChanged: (s) => {
        this.cameraCtrl.setSensitivity(s.mouseSensitivity);
        soundEngine.setVolumes(s.masterVolume, s.sfxVolume);
        this.renderer.shadowMap.enabled = s.shadowsEnabled;
      },
    });
  }

  public async bootstrap(): Promise<void> {
    this.bindInputListeners();
    await this.assets.loadAll(this.renderer.capabilities.getMaxAnisotropy(), (p, lbl) => {
      this.ui.setLoadingProgress(p * 0.85, lbl);
    });

    this.ui.setLoadingProgress(0.9, "Building Dark Industrial City & Rapier Physics...");
    this.world = buildIndustrialCity(this.scene, this.assets);
    this.navGrid = new NavGrid(this.world.colliders);
    await this.physics.init(this.world.colliders, this.world.playerSpawn);

    this.player = new PlayerController(this.cameraCtrl.camera, this.assets);
    this.combat = new CombatSystem(this.scene);
    this.enemyMgr = new EnemyManager(this.scene, this.assets);
    this.coins = new CoinManager(this.scene);

    this.ui.setLoadingProgress(0.96, "Connecting to PyTorch LSTM AI Service...");
    const health = await this.backend.checkHealth();
    if (health.modelLoaded) {
      this.roundNumber = 2;
    }

    this.ui.setLoadingProgress(1.0, "Ready.");
    this.ui.hideLoading();
    this.phase = "menu";
    this.ui.showMainMenu(health.connected, health.modelLoaded, health.modelVersion);

    this.lastFrameMs = performance.now();
    requestAnimationFrame((t) => this.loop(t));
  }

  private getEffectiveAIMode(): AIMode {
    const modePref = this.ui.settings.aiDemoMode;
    if (modePref !== "auto") {
      if (modePref !== "traditional" && !this.backend.modelLoaded) return "traditional";
      return modePref;
    }
    if (this.roundNumber <= 1 || !this.backend.modelLoaded) return "traditional";
    if (this.roundNumber === 2) return "lstm";
    return "hybrid";
  }

  private getRoundTitle(r: number): string {
    if (r === 1) return "THE OBSERVATION";
    if (r === 2) return "THE HUNT";
    return "ADAPTIVE SURVIVAL";
  }

  private async startRound(roundNum: number, newSession: boolean): Promise<void> {
    soundEngine.init();
    soundEngine.playUI(true);
    this.roundNumber = roundNum;
    if (newSession) {
      this.sessionId = `echo-${Date.now().toString(36)}`;
    }

    const sessInfo = await this.backend.startSession(this.sessionId, this.roundNumber);
    this.currentRoundId = sessInfo?.round_id;
    this.activeDroneAssignments = sessInfo?.drone_assignments ?? [];

    this.player.reset(this.world.playerSpawn, this.physics);
    this.cameraCtrl.yaw = 0;
    this.cameraCtrl.pitch = 0;
    this.prevHealth = this.player.health;
    this.combat.reset();
    this.coins.spawnAll();
    this.enemyMgr.spawnRoundWave(
      this.roundNumber,
      this.world.enemySpawns,
      this.getEffectiveAIMode() !== "traditional" ? this.activeDroneAssignments : []
    );
    if (this.getEffectiveAIMode() !== "traditional" && sessInfo?.previous_path?.length) {
      this.enemyMgr.setPreviousPath(sessInfo.previous_path);
    } else {
      this.enemyMgr.clearPreviousPath();
    }
    this.recorder.startRound(this.sessionId, this.roundNumber, this.currentRoundId);

    this.survivalTimeSec = 0;
    this.uploadTimer = 0;
    this.predictTimer = 0;
    this.metricsTimer = 0;
    this.lastPrediction = null;
    this.liveAccuracy = 0;
    this.evaluatedPredictions = 0;

    this.phase = "playing";
    this.ui.showHUD();
    this.requestPointerLock();
  }

  private resumeGame(): void {
    soundEngine.playUI(true);
    this.ui.hidePause();
    this.phase = "playing";
    this.requestPointerLock();
  }

  private returnToMainMenu(): void {
    this.stopTrainingPoll();
    this.releasePointerLock();
    this.enemyMgr.clear();
    this.enemyMgr.clearPreviousPath();
    this.coins.clear();
    this.combat.clearEntities();
    this.phase = "menu";
    void this.backend.checkHealth().then((h) => {
      this.ui.showMainMenu(h.connected, h.modelLoaded, h.modelVersion);
    });
  }

  private async beginTrainingFlow(): Promise<void> {
    this.releasePointerLock();
    this.phase = "training";
    this.ui.showTrainingScreen();

    // Ensure backend is awake; if it was offline during Round 1, upload all buffered samples now
    const health = await this.backend.checkHealth();
    if (!health.connected) {
      this.ui.updateTrainingProgress(null);
      return;
    }

    const leftover = this.recorder.drainUploadBatch(1);
    if (leftover.length > 0) {
      const ok = await this.backend.uploadGameplayBatch(leftover);
      if (!ok) {
        this.recorder.requeueBatch(leftover);
      }
    }

    const continueTraining = this.roundNumber >= 2 && this.backend.modelLoaded;
    const initStatus = await this.backend.startTraining({
      sessionId: this.sessionId,
      roundNumber: this.roundNumber,
      epochs: 35,
      continueTraining,
      scope: "all",
    });

    this.ui.updateTrainingProgress(initStatus);
    if (!initStatus) return;

    this.stopTrainingPoll();
    this.trainingPollTimer = window.setInterval(async () => {
      const st = await this.backend.getTrainingStatus();
      this.ui.updateTrainingProgress(st);
      if (!st || st.status === "completed" || st.status === "failed" || st.status === "insufficient_data") {
        this.stopTrainingPoll();
      }
    }, 350);
  }

  private stopTrainingPoll(): void {
    if (this.trainingPollTimer !== null) {
      window.clearInterval(this.trainingPollTimer);
      this.trainingPollTimer = null;
    }
  }

  private requestPointerLock(): void {
    try {
      if (document.pointerLockElement !== this.canvas && this.canvas.requestPointerLock) {
        const res = this.canvas.requestPointerLock() as unknown as Promise<void> | undefined;
        if (res && typeof res.catch === "function") {
          res.catch(() => {
            // Pointer lock may be blocked in embedded webviews; click-drag aim remains active
          });
        }
      }
    } catch {
      // Ignore pointer-lock errors in sandboxed frames
    }
  }

  private releasePointerLock(): void {
    if (document.pointerLockElement === this.canvas) {
      document.exitPointerLock?.();
    }
  }

  private bindInputListeners(): void {
    window.addEventListener("resize", () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      this.cameraCtrl.setAspect(w / h);
      this.renderer.setSize(w, h);
      this.composer.setSize(w, h);
      this.bloomPass.setSize(w, h);
    });

    document.addEventListener("pointerlockchange", () => {
      this.pointerLocked = document.pointerLockElement === this.canvas;
      if (!this.pointerLocked && this.phase === "playing" && !this.ui.isDashboardOpen()) {
        this.player.clearKeys();
        this.mouseDown = false;
      }
    });

    this.canvas.addEventListener("click", () => {
      soundEngine.init();
      if (this.phase === "playing" && !this.pointerLocked && !this.ui.isDashboardOpen()) {
        this.requestPointerLock();
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (this.phase === "playing" && (this.pointerLocked || this.mouseDown)) {
        this.cameraCtrl.applyMouseDelta(e.movementX, e.movementY);
      }
    });

    window.addEventListener("wheel", (e) => {
      if (this.phase === "playing") {
        this.cameraCtrl.adjustZoom(e.deltaY);
      }
    });

    window.addEventListener("mousedown", (e) => {
      if (e.button === 0 && this.phase === "playing" && !this.ui.isDashboardOpen()) {
        this.mouseDown = true;
      }
    });

    window.addEventListener("mouseup", (e) => {
      if (e.button === 0) this.mouseDown = false;
    });

    window.addEventListener("keydown", (e) => {
      if (e.code === "Tab" && (this.phase === "playing" || this.phase === "paused")) {
        e.preventDefault();
        if (this.ui.isDashboardOpen()) {
          this.ui.closeDashboard();
          if (this.phase === "playing") this.requestPointerLock();
        } else {
          this.releasePointerLock();
          this.player.clearKeys();
          void this.ui.openDashboard(
            this.roundNumber,
            MOVEMENT_CLASSES[this.recorder.lastObservedDirection],
            this.lastPrediction?.predicted_label ?? "--",
            this.lastPrediction?.confidence ?? 0
          );
        }
        return;
      }

      if (e.code === "Escape") {
        if (this.ui.isDashboardOpen()) {
          this.ui.closeDashboard();
          return;
        }
        if (this.phase === "playing") {
          this.phase = "paused";
          this.player.clearKeys();
          this.mouseDown = false;
          this.releasePointerLock();
          this.ui.showPause();
        } else if (this.phase === "paused") {
          this.resumeGame();
        }
        return;
      }

      if (this.phase !== "playing") return;

      this.player.setKey(e.code, true);
      if (e.code === "Space") {
        e.preventDefault();
        this.player.triggerJump();
      } else if (e.code === "KeyC" || e.code === "ControlLeft") {
        this.player.triggerDodge(this.cameraCtrl);
      } else if (e.code === "KeyR") {
        this.combat.startReload();
      }
    });

    window.addEventListener("keyup", (e) => {
      this.player?.setKey(e.code, false);
    });
  }

  private getHUDState(): HUDState {
    const guardSummary =
      this.activeDroneAssignments.length > 0
        ? this.activeDroneAssignments
            .slice(0, 4)
            .map((a) => `${a.drone}→C${a.coin_id}`)
            .join(" · ")
        : "PATROL DEFAULT";

    return {
      health: this.player.health,
      maxHealth: this.player.maxHealth,
      stamina: this.player.stamina,
      maxStamina: this.player.maxStamina,
      ammo: this.combat.ammo,
      maxAmmo: this.combat.maxAmmo,
      reserveAmmo: this.combat.reserveAmmo,
      isReloading: this.combat.isReloading,
      roundNumber: this.roundNumber,
      roundTitle: this.getRoundTitle(this.roundNumber),
      aiMode: this.getEffectiveAIMode(),
      enemiesAlive: this.enemyMgr.getAliveCount(),
      enemiesTotal: this.enemyMgr.totalSpawned,
      enemiesDefeated: this.enemyMgr.defeatedCount,
      coinsCollected: this.coins.collectedCount,
      coinsTotal: this.coins.totalCoins,
      playerPosX: this.player.position.x,
      playerPosZ: this.player.position.z,
      survivalTimeSec: this.survivalTimeSec,
      samplesCollected: this.recorder.getTotalCollected(),
      backendConnected: this.backend.connected,
      modelLoaded: this.backend.modelLoaded,
      modelVersion: this.backend.modelVersion,
      lastObservedLabel: MOVEMENT_CLASSES[this.recorder.lastObservedDirection],
      predictedLabel: this.lastPrediction?.predicted_label ?? "--",
      predictionConfidence: this.lastPrediction?.confidence ?? 0,
      predictedCoinId: this.lastPrediction?.predicted_coin_id ?? 0,
      predictedCoinName: this.lastPrediction?.predicted_coin_name ?? "--",
      coinConfidence: this.lastPrediction?.coin_confidence ?? 0,
      droneGuardSummary: guardSummary,
      liveAccuracy: this.liveAccuracy,
      evaluatedPredictions: this.evaluatedPredictions,
      hitMarkerTimer: this.combat.hitMarkerTimer,
      damageFlashTimer: this.damageFlashTimer,
    };
  }

  private async finishRound(victory: boolean): Promise<void> {
    this.phase = victory ? "round_complete" : "gameover";
    this.mouseDown = false;
    this.player.clearKeys();
    this.releasePointerLock();
    soundEngine.playRoundOutcome(victory);

    const batch = this.recorder.drainUploadBatch(1);
    if (batch.length > 0) {
      const ok = await this.backend.uploadGameplayBatch(batch);
      if (!ok) {
        this.recorder.requeueBatch(batch);
      }
    }
    await this.backend.endSession({
      sessionId: this.sessionId,
      roundId: this.currentRoundId,
      outcome: victory ? "victory" : "defeated",
      survivalTimeSec: this.survivalTimeSec,
      enemiesDefeated: this.enemyMgr.defeatedCount,
    });

    const hud = this.getHUDState();
    if (victory) {
      this.ui.showRoundComplete(hud, this.recorder.getClassCounts());
    } else {
      this.ui.showGameOver(hud);
    }
  }

  private loop(nowMs: number): void {
    const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastFrameMs) / 1000));
    this.lastFrameMs = nowMs;

    if (this.phase === "playing" && !this.ui.isDashboardOpen()) {
      this.survivalTimeSec += dt;

      // Player & 1st-Person Soldier Camera
      this.player.update(dt, this.cameraCtrl, this.physics);
      const horizSpeed = Math.hypot(this.player.velocity.x, this.player.velocity.z);
      this.cameraCtrl.update(
        dt,
        this.player.position,
        horizSpeed,
        this.player.isGrounded,
        this.player.isSprinting
      );

      if (this.player.health < this.prevHealth) {
        this.damageFlashTimer = 0.28;
      }
      this.prevHealth = this.player.health;
      this.damageFlashTimer = Math.max(0, this.damageFlashTimer - dt);

      if (this.mouseDown && !this.ui.isDashboardOpen()) {
        this.combat.tryPlayerShoot(
          this.player,
          this.cameraCtrl,
          this.physics,
          this.enemyMgr.getTargets(),
          () => {
            this.enemyMgr.defeatedCount += 1;
          }
        );
      }

      const aiMode = this.getEffectiveAIMode();
      this.enemyMgr.update(
        dt,
        this.player.position,
        this.cameraCtrl.yaw,
        aiMode,
        this.lastPrediction,
        this.navGrid,
        this.physics,
        this.combat,
        this.cameraCtrl.camera.position
      );
      this.combat.update(dt, this.player, this.physics, this.cameraCtrl);
      this.coins.update(dt, this.player.position, () => {
        this.player.health = Math.min(this.player.maxHealth, this.player.health + 10);
        this.combat.reserveAmmo += 15;
      });

      this.recorder.recordStep({
        nowMs,
        playerPos: this.player.position,
        playerVel: this.player.velocity,
        moveDirection: this.player.currentDirectionClass,
        isSprinting: this.player.isSprinting,
        isGrounded: this.player.isGrounded,
        isDodging: this.player.isDodging,
        nearestEnemyDist: this.enemyMgr.getNearestDistance(this.player.position),
        coverPositions: this.world.coverPositions,
      });

      this.uploadTimer += dt;
      if (this.uploadTimer >= 2.0) {
        this.uploadTimer = 0;
        const batch = this.recorder.drainUploadBatch(8);
        if (batch.length > 0) {
          void this.backend.uploadGameplayBatch(batch).then((ok) => {
            if (!ok) this.recorder.requeueBatch(batch);
          });
        }
      }

      this.predictTimer += dt;
      if (this.predictTimer >= 0.35 && this.backend.modelLoaded) {
        this.predictTimer = 0;
        const seq = this.recorder.getRecentSequence(20);
        if (seq.length >= 5) {
          void this.backend
            .requestPrediction({
              sessionId: this.sessionId,
              roundNumber: this.roundNumber,
              timestampMs: Math.round(nowMs),
              records: seq,
              actualCurrentClass: this.player.currentDirectionClass,
            })
            .then((pred) => {
              if (pred) {
                this.lastPrediction = pred;
                if (pred.drone_assignments?.length) {
                  this.activeDroneAssignments = pred.drone_assignments;
                }
              }
            });
        }
      }

      // Auto-reconnect if backend came online later
      if (!this.backend.connected) {
        this.reconnectTimer += dt;
        if (this.reconnectTimer >= 4.0) {
          this.reconnectTimer = 0;
          void this.backend.checkHealth();
        }
      }

      this.metricsTimer += dt;
      if (this.metricsTimer >= 2.5) {
        this.metricsTimer = 0;
        void this.backend.getMetrics(this.sessionId).then((m) => {
          if (m) {
            this.liveAccuracy = m.prediction_stats.live_accuracy;
            this.evaluatedPredictions = m.prediction_stats.evaluated_predictions;
          }
        });
      }

      this.ui.updateHUD(this.getHUDState(), this.pointerLocked);

      if (this.player.isDead) {
        void this.finishRound(false);
      } else if (
        this.coins.collectedCount >= this.coins.totalCoins ||
        (this.enemyMgr.getAliveCount() === 0 && this.enemyMgr.totalSpawned > 0)
      ) {
        void this.finishRound(true);
      }
    } else if (this.phase === "menu") {
      // Gentle cinematic camera orbit over the dark illuminated city
      const t = nowMs * 0.00018;
      this.cameraCtrl.camera.position.set(Math.cos(t) * 34, 14, Math.sin(t) * 34 - 10);
      this.cameraCtrl.camera.lookAt(0, 2.5, -14);
    }

    this.composer.render();
    requestAnimationFrame((t) => this.loop(t));
  }
}
