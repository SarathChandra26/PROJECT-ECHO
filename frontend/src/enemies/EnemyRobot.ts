import * as THREE from "three";
import type { CombatSystem, EnemyTarget } from "../combat/CombatSystem";
import type { PhysicsWorld } from "../physics/PhysicsWorld";
import { normalizeModelToHeight, type AssetManager } from "../utils/assets";
import { soundEngine } from "../utils/audio";
import type { AIMode, DroneAssignment, EnemyType, PredictionResult } from "../utils/types";
import type { NavGrid } from "../world/NavGrid";

interface EnemyStats {
  label: string;
  maxHealth: number;
  speed: number;
  detectRadius: number;
  attackRadius: number;
  fireInterval: number;
  projectileSpeed: number;
  damage: number;
  hitRadius: number;
  targetHeight: number;
  accentColor: number;
  leadSeconds: number;
}

const ENEMY_CONFIGS: Record<EnemyType, EnemyStats> = {
  scout: {
    label: "SCOUT",
    maxHealth: 70,
    speed: 6.4,
    detectRadius: 34,
    attackRadius: 18,
    fireInterval: 1.25,
    projectileSpeed: 20,
    damage: 7,
    hitRadius: 0.72,
    targetHeight: 1.55,
    accentColor: 0x00e5ff,
    leadSeconds: 0.45,
  },
  hunter: {
    label: "HUNTER",
    maxHealth: 105,
    speed: 4.7,
    detectRadius: 40,
    attackRadius: 26,
    fireInterval: 1.55,
    projectileSpeed: 22,
    damage: 11,
    hitRadius: 0.85,
    targetHeight: 2.25,
    accentColor: 0xff9f1c,
    leadSeconds: 0.65,
  },
  guardian: {
    label: "GUARDIAN",
    maxHealth: 165,
    speed: 3.4,
    detectRadius: 36,
    attackRadius: 24,
    fireInterval: 1.9,
    projectileSpeed: 18,
    damage: 15,
    hitRadius: 1.1,
    targetHeight: 3.05,
    accentColor: 0xff3b5c,
    leadSeconds: 0.72,
  },
};

const CLASS_TO_LOCAL: Record<number, [number, number]> = {
  0: [0, -1],
  1: [0, 1],
  2: [-1, 0],
  3: [1, 0],
  4: [-0.707, -0.707],
  5: [0.707, -0.707],
  6: [-0.707, 0.707],
  7: [0.707, 0.707],
  8: [0, 0],
};

export function predictedClassToWorldOffset(
  predClass: number,
  playerYaw: number,
  leadDistance: number
): THREE.Vector3 {
  const [lx, lz] = CLASS_TO_LOCAL[predClass] ?? [0, 0];
  const fwd = new THREE.Vector3(-Math.sin(playerYaw), 0, -Math.cos(playerYaw));
  const right = new THREE.Vector3(Math.cos(playerYaw), 0, -Math.sin(playerYaw));
  return new THREE.Vector3()
    .addScaledVector(fwd, -lz * leadDistance)
    .addScaledVector(right, lx * leadDistance);
}

function drawDroneLabel(canvas: HTMLCanvasElement, text: string, colorHex: string): void {
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgba(6, 12, 22, 0.82)";
  ctx.strokeStyle = colorHex;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(4, 4, canvas.width - 8, canvas.height - 8, 10);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 24px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, canvas.width / 2, canvas.height / 2);
}

export class EnemyRobot implements EnemyTarget {
  public group = new THREE.Group();
  public position: THREE.Vector3;
  public health: number;
  public maxHealth: number;
  public isDead = false;
  public readonly hitRadius: number;
  public readonly hitHeight: number;
  public readonly stats: EnemyStats;

  public assignedCoin: DroneAssignment | null = null;

  private mixer: THREE.AnimationMixer | null = null;
  private actions = new Map<string, THREE.AnimationAction>();
  private activeAction: THREE.AnimationAction | null = null;
  private hpFillMesh!: THREE.Mesh;
  private hpBarGroup = new THREE.Group();
  private labelCanvas!: HTMLCanvasElement;
  private labelTex!: THREE.CanvasTexture;
  private lastLabelText = "";
  private visualRoot: THREE.Object3D | null = null;

  private path: THREE.Vector3[] = [];
  private pathTimer = 0;
  private fireTimer: number;
  private reactionBufferTimer = 0;
  private cachedPredOffset = new THREE.Vector3();
  private deathTimer = 0;
  private strafeSign = Math.random() < 0.5 ? 1 : -1;

  constructor(
    public readonly id: string,
    public readonly droneCode: string, // "A".."H"
    public readonly type: EnemyType,
    spawnPos: THREE.Vector3,
    private scene: THREE.Scene,
    assets: AssetManager,
    difficultyScale = 1.0
  ) {
    this.stats = ENEMY_CONFIGS[type];
    this.maxHealth = Math.round(this.stats.maxHealth * difficultyScale);
    this.health = this.maxHealth;
    this.hitRadius = this.stats.hitRadius;
    this.hitHeight = this.stats.targetHeight;
    this.position = spawnPos.clone();
    this.fireTimer = 0.9 + Math.random() * 1.1;

    this.buildVisual(assets);
    this.group.position.copy(this.position);
    this.scene.add(this.group);
  }

  private buildVisual(assets: AssetManager): void {
    const model = assets.cloneModel(this.type);
    if (model) {
      const { wrapper } = normalizeModelToHeight(model, this.stats.targetHeight, true);
      this.group.add(wrapper);
      this.visualRoot = wrapper;

      const clips = assets.getAnimations(this.type);
      if (clips.length > 0) {
        this.mixer = new THREE.AnimationMixer(model);
        for (const clip of clips) {
          this.actions.set(clip.name, this.mixer.clipAction(clip));
        }
        this.playAnim("CharacterArmature|Idle");
      }
    } else {
      const body = new THREE.Mesh(
        new THREE.BoxGeometry(0.9, this.stats.targetHeight, 0.9),
        new THREE.MeshStandardMaterial({ color: this.stats.accentColor, roughness: 0.4, metalness: 0.7 })
      );
      body.position.y = this.stats.targetHeight * 0.5;
      body.castShadow = true;
      this.group.add(body);
    }

    const core = new THREE.Mesh(
      new THREE.SphereGeometry(0.14, 8, 8),
      new THREE.MeshBasicMaterial({ color: this.stats.accentColor })
    );
    core.position.set(0, this.stats.targetHeight * 0.72, 0.35);
    this.group.add(core);

    // Floating health bar + Drone A..H badge
    this.hpBarGroup.position.set(0, this.stats.targetHeight + 0.52, 0);
    const bg = new THREE.Mesh(
      new THREE.PlaneGeometry(1.3, 0.14),
      new THREE.MeshBasicMaterial({ color: 0x0b0f17, side: THREE.DoubleSide })
    );
    this.hpFillMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1.24, 0.09),
      new THREE.MeshBasicMaterial({ color: this.stats.accentColor, side: THREE.DoubleSide })
    );
    this.hpFillMesh.position.z = 0.01;

    this.labelCanvas = document.createElement("canvas");
    this.labelCanvas.width = 256;
    this.labelCanvas.height = 56;
    const colorHex = `#${this.stats.accentColor.toString(16).padStart(6, "0")}`;
    drawDroneLabel(this.labelCanvas, `DRONE ${this.droneCode}`, colorHex);
    this.lastLabelText = `DRONE ${this.droneCode}`;
    this.labelTex = new THREE.CanvasTexture(this.labelCanvas);
    this.labelTex.colorSpace = THREE.SRGBColorSpace;
    const badge = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: this.labelTex, transparent: true, depthTest: false })
    );
    badge.scale.set(1.75, 0.4, 1);
    badge.position.set(0, 0.36, 0);

    this.hpBarGroup.add(bg, this.hpFillMesh, badge);
    this.group.add(this.hpBarGroup);
  }

  public setAssignedCoin(assignment: DroneAssignment | null): void {
    this.assignedCoin = assignment;
    const nextText = assignment
      ? `DRONE ${this.droneCode} → C${assignment.coin_id}`
      : `DRONE ${this.droneCode}`;
    if (nextText !== this.lastLabelText) {
      this.lastLabelText = nextText;
      const colorHex = `#${this.stats.accentColor.toString(16).padStart(6, "0")}`;
      drawDroneLabel(this.labelCanvas, nextText, colorHex);
      this.labelTex.needsUpdate = true;
    }
  }

  private playAnim(name: string, fade = 0.18, loopOnce = false): void {
    if (!this.mixer) return;
    const clip =
      this.actions.get(name) ??
      this.actions.get("CharacterArmature|Idle") ??
      this.actions.values().next().value;
    if (!clip || clip === this.activeAction) return;

    clip.reset();
    if (loopOnce) {
      clip.setLoop(THREE.LoopOnce, 1);
      clip.clampWhenFinished = true;
    } else {
      clip.setLoop(THREE.LoopRepeat, Infinity);
    }
    clip.play();
    if (this.activeAction) {
      this.activeAction.crossFadeTo(clip, fade, true);
    }
    this.activeAction = clip;
  }

  public takeDamage(dmg: number): boolean {
    if (this.isDead) return false;
    this.health = Math.max(0, this.health - dmg);
    const ratio = this.health / this.maxHealth;
    this.hpFillMesh.scale.x = Math.max(0.001, ratio);
    this.hpFillMesh.position.x = -(1 - ratio) * 0.62;

    if (this.health <= 0) {
      this.isDead = true;
      this.hpBarGroup.visible = false;
      const deathClip = this.actions.has("CharacterArmature|Dead")
        ? "CharacterArmature|Dead"
        : "CharacterArmature|Death";
      this.playAnim(deathClip, 0.1, true);
      this.deathTimer = 2.0;
      return true;
    }
    return false;
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    playerYaw: number,
    aiMode: AIMode,
    prediction: PredictionResult | null,
    navGrid: NavGrid,
    physics: PhysicsWorld,
    combat: CombatSystem,
    cameraPos: THREE.Vector3
  ): boolean {
    this.mixer?.update(dt);

    if (this.isDead) {
      this.deathTimer -= dt;
      return this.deathTimer > 0;
    }

    this.hpBarGroup.lookAt(cameraPos);

    if (this.type === "scout" && this.visualRoot) {
      this.visualRoot.position.y = 0.55 + Math.sin(performance.now() * 0.004 + this.droneCode.charCodeAt(0)) * 0.14;
    }

    const toPlayer = new THREE.Vector3().subVectors(playerPos, this.position);
    toPlayer.y = 0;
    const distToPlayer = toPlayer.length();

    this.reactionBufferTimer -= dt;
    if (this.reactionBufferTimer <= 0) {
      this.reactionBufferTimer = 0.18;
      if (aiMode !== "traditional" && prediction && prediction.model_loaded && prediction.confidence >= 0.32) {
        const leadDist = 5.0 * this.stats.leadSeconds;
        this.cachedPredOffset.copy(
          predictedClassToWorldOffset(prediction.predicted_class, playerYaw, leadDist)
        );
      } else {
        this.cachedPredOffset.set(0, 0, 0);
      }
    }

    const eyeFrom = new THREE.Vector3(this.position.x, 1.4, this.position.z);
    const eyeTo = new THREE.Vector3(playerPos.x, 1.45, playerPos.z);
    const hasLOS = distToPlayer <= this.stats.detectRadius && physics.hasLineOfSight(eyeFrom, eyeTo);

    // Determine navigation destination:
    // In LSTM / Hybrid mode (Round 2+), drones actively travel to & guard their assigned LSTM-predicted Coin!
    // If player comes close or engages, they intercept using LSTM predicted trajectory.
    let navGoal: THREE.Vector3 | null = null;
    let atGuardPost = false;

    if (aiMode !== "traditional" && this.assignedCoin) {
      const coinPos = new THREE.Vector3(this.assignedCoin.x, 0, this.assignedCoin.z);
      const distToCoin = Math.hypot(coinPos.x - this.position.x, coinPos.z - this.position.z);
      if (distToPlayer > 18.0 && distToCoin > 3.2) {
        // March straight to the predicted Coin / building to block the player!
        navGoal = coinPos;
      } else if (distToPlayer <= 18.0) {
        const intercept = playerPos.clone().add(this.cachedPredOffset);
        navGoal = navGrid.isBlockedWorld(intercept.x, intercept.z) ? playerPos.clone() : intercept;
      } else {
        atGuardPost = true;
      }
    } else if (distToPlayer <= this.stats.detectRadius) {
      navGoal = playerPos.clone();
    }

    let moving = false;
    const idealMinDist = this.type === "scout" ? 7.0 : this.type === "hunter" ? 13.0 : 10.5;

    if (navGoal && (!hasLOS || distToPlayer > idealMinDist || (aiMode !== "traditional" && distToPlayer > 18.0))) {
      this.pathTimer -= dt;
      if (this.pathTimer <= 0 || this.path.length === 0) {
        this.pathTimer = this.type === "scout" ? 0.5 : 0.75;
        this.path = navGrid.findPath(this.position, navGoal);
      }

      if (this.path.length > 0) {
        const wp = this.path[0];
        const stepVec = new THREE.Vector3(wp.x - this.position.x, 0, wp.z - this.position.z);
        if (stepVec.length() < 1.1) {
          this.path.shift();
        } else {
          stepVec.normalize();
          const nx = this.position.x + stepVec.x * this.stats.speed * dt;
          const nz = this.position.z + stepVec.z * this.stats.speed * dt;
          if (!navGrid.isBlockedWorld(nx, nz)) {
            this.position.x = nx;
            this.position.z = nz;
            moving = true;
          }
        }
      }
    } else if (hasLOS && this.type !== "guardian" && distToPlayer < idealMinDist) {
      const tangent = new THREE.Vector3(-toPlayer.z, 0, toPlayer.x).normalize().multiplyScalar(this.strafeSign);
      const nx = this.position.x + tangent.x * (this.stats.speed * 0.65) * dt;
      const nz = this.position.z + tangent.z * (this.stats.speed * 0.65) * dt;
      if (!navGrid.isBlockedWorld(nx, nz)) {
        this.position.x = nx;
        this.position.z = nz;
        moving = true;
      } else {
        this.strafeSign *= -1;
      }
    } else if (atGuardPost && this.assignedCoin) {
      // Subtle patrol orbit around the guarded Coin
      const angle = performance.now() * 0.0012 + this.droneCode.charCodeAt(0);
      const ox = this.assignedCoin.x + Math.cos(angle) * 2.4;
      const oz = this.assignedCoin.z + Math.sin(angle) * 2.4;
      const step = new THREE.Vector3(ox - this.position.x, 0, oz - this.position.z);
      if (step.length() > 0.25 && !navGrid.isBlockedWorld(ox, oz)) {
        step.normalize();
        this.position.x += step.x * (this.stats.speed * 0.45) * dt;
        this.position.z += step.z * (this.stats.speed * 0.45) * dt;
        moving = true;
      }
    }

    this.group.position.copy(this.position);

    const lookTarget = hasLOS ? playerPos.clone().add(this.cachedPredOffset) : navGoal ?? playerPos;
    const faceVec = new THREE.Vector3(lookTarget.x - this.position.x, 0, lookTarget.z - this.position.z);
    if (faceVec.lengthSq() > 0.01) {
      const desiredYaw = Math.atan2(faceVec.x, faceVec.z);
      const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), desiredYaw);
      this.group.quaternion.slerp(q, Math.min(1, dt * 8));
    }

    this.fireTimer -= dt;
    if (hasLOS && distToPlayer <= this.stats.attackRadius && this.fireTimer <= 0) {
      this.fireTimer = this.stats.fireInterval + (Math.random() - 0.5) * 0.3;
      const aimPos = playerPos.clone().add(new THREE.Vector3(0, 1.35, 0));
      if (aiMode !== "traditional" && this.cachedPredOffset.lengthSq() > 0.05) {
        const travelFactor = Math.min(1.0, distToPlayer / this.stats.projectileSpeed);
        aimPos.addScaledVector(this.cachedPredOffset, travelFactor);
      }

      const muzzle = new THREE.Vector3(this.position.x, this.stats.targetHeight * 0.72, this.position.z);
      const dir = new THREE.Vector3().subVectors(aimPos, muzzle).normalize();

      const spread = aiMode === "traditional" ? 0.08 : 0.048;
      dir.x += (Math.random() - 0.5) * spread;
      dir.y += (Math.random() - 0.5) * spread * 0.4;
      dir.z += (Math.random() - 0.5) * spread;
      dir.normalize();

      combat.spawnEnemyProjectile(muzzle, dir, this.stats.projectileSpeed, this.stats.damage);
      soundEngine.playEnemyLaser(this.type === "scout" ? 1.25 : this.type === "guardian" ? 0.72 : 1.0);
      this.playAnim("CharacterArmature|Shoot", 0.08, false);
    } else if (moving) {
      this.playAnim(this.type === "scout" ? "CharacterArmature|Run" : "CharacterArmature|Walk");
    } else {
      this.playAnim("CharacterArmature|Idle");
    }

    return true;
  }

  public dispose(): void {
    this.labelTex?.dispose();
    this.scene.remove(this.group);
  }
}
