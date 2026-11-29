import * as THREE from "three";
import type { CombatSystem, EnemyTarget } from "../combat/CombatSystem";
import type { PhysicsWorld } from "../physics/PhysicsWorld";
import type { AssetManager } from "../utils/assets";
import type { AIMode, DroneAssignment, EnemyType, PathPoint, PredictionResult } from "../utils/types";
import type { NavGrid } from "../world/NavGrid";
import { EnemyRobot } from "./EnemyRobot";

const DRONE_CODES = ["A", "B", "C", "D", "E", "F", "G", "H"] as const;

export class EnemyManager {
  public enemies: EnemyRobot[] = [];
  public totalSpawned = 0;
  public defeatedCount = 0;

  private predictionMarker: THREE.Group;
  private markerDiamond: THREE.Mesh;
  private prevPathGroup = new THREE.Group();

  constructor(private scene: THREE.Scene, private assets: AssetManager) {
    // Floating yellow holographic beacon at the LSTM's predicted target spot
    this.predictionMarker = new THREE.Group();
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.65, 0.95, 28),
      new THREE.MeshBasicMaterial({ color: 0xffd633, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
    );
    ring.rotation.x = -Math.PI / 2;
    this.markerDiamond = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.32, 0),
      new THREE.MeshBasicMaterial({ color: 0xffe45c })
    );
    this.markerDiamond.position.y = 0.95;
    this.predictionMarker.add(ring, this.markerDiamond);
    this.predictionMarker.visible = false;
    this.scene.add(this.predictionMarker);
    this.scene.add(this.prevPathGroup);
  }

  public setPreviousPath(points: PathPoint[]): void {
    this.clearPreviousPath();
    if (!points || points.length < 2) return;

    const vecs = points.map((p) => new THREE.Vector3(p.x, 0.45, p.z));
    const lineGeo = new THREE.BufferGeometry().setFromPoints(vecs);
    const lineMat = new THREE.LineBasicMaterial({
      color: 0xffd633,
      transparent: true,
      opacity: 0.88,
    });
    const trailLine = new THREE.Line(lineGeo, lineMat);
    this.prevPathGroup.add(trailLine);

    // Floating yellow marker beads along the previous game's path
    const nodeGeo = new THREE.OctahedronGeometry(0.14, 0);
    const nodeMat = new THREE.MeshBasicMaterial({ color: 0xffe866 });
    const inst = new THREE.InstancedMesh(nodeGeo, nodeMat, vecs.length);
    const dummy = new THREE.Object3D();
    vecs.forEach((v, idx) => {
      dummy.position.copy(v);
      dummy.rotation.set(0, idx * 0.4, 0);
      dummy.updateMatrix();
      inst.setMatrixAt(idx, dummy.matrix);
    });
    this.prevPathGroup.add(inst);
  }

  public clearPreviousPath(): void {
    while (this.prevPathGroup.children.length > 0) {
      const child = this.prevPathGroup.children[0];
      this.prevPathGroup.remove(child);
      if ((child as THREE.Line).geometry) {
        (child as THREE.Line).geometry.dispose();
      }
      if ((child as THREE.Mesh).material) {
        const m = (child as THREE.Mesh).material;
        if (Array.isArray(m)) m.forEach((x) => x.dispose());
        else m.dispose();
      }
    }
  }

  public spawnRoundWave(
    roundNumber: number,
    spawns: THREE.Vector3[],
    initialAssignments: DroneAssignment[] = []
  ): void {
    this.clear();
    const roster: EnemyType[] = [
      "scout",    // Drone A
      "scout",    // Drone B
      "scout",    // Drone C
      "scout",    // Drone D
      "hunter",   // Drone E
      "hunter",   // Drone F
      "guardian", // Drone G
      "guardian", // Drone H
    ];

    const diffScale = 1 + Math.min(0.4, (roundNumber - 1) * 0.1);
    roster.forEach((type, idx) => {
      const code = DRONE_CODES[idx];
      const sp = spawns[idx % spawns.length].clone();
      sp.x += ((idx % 3) - 1) * 2.2;
      sp.z += (Math.floor(idx / 3) - 1) * 2.0;

      const bot = new EnemyRobot(
        `drone_${code}_r${roundNumber}`,
        code,
        type,
        sp,
        this.scene,
        this.assets,
        diffScale
      );
      const assign = initialAssignments.find((a) => a.drone === code) ?? initialAssignments[idx] ?? null;
      bot.setAssignedCoin(assign);
      this.enemies.push(bot);
    });
    this.totalSpawned = this.enemies.length;
    this.defeatedCount = 0;
  }

  public applyDroneAssignments(assignments: DroneAssignment[]): void {
    if (!assignments || assignments.length === 0) return;
    for (const bot of this.enemies) {
      if (bot.isDead) continue;
      const match = assignments.find((a) => a.drone === bot.droneCode);
      if (match) {
        bot.setAssignedCoin(match);
      }
    }
  }

  public getTargets(): EnemyTarget[] {
    return this.enemies;
  }

  public getAliveCount(): number {
    return this.enemies.filter((e) => !e.isDead).length;
  }

  public getNearestDistance(pos: THREE.Vector3): number {
    let minD = 99.0;
    for (const e of this.enemies) {
      if (e.isDead) continue;
      const d = e.position.distanceTo(pos);
      if (d < minD) minD = d;
    }
    return minD;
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
  ): void {
    if (aiMode !== "traditional" && prediction?.drone_assignments?.length) {
      this.applyDroneAssignments(prediction.drone_assignments);
    }

    // Gentle floating animation for the yellow previous-game path
    if (this.prevPathGroup.children.length > 0) {
      this.prevPathGroup.position.y = Math.sin(performance.now() * 0.0024) * 0.08;
    }

    // Floating yellow marker at the LSTM's predicted map target (pred_x, pred_z)
    if (aiMode !== "traditional" && prediction && prediction.model_loaded && prediction.predicted_pos) {
      this.predictionMarker.visible = true;
      this.predictionMarker.position.set(prediction.predicted_pos.x, 0.08, prediction.predicted_pos.z);
      this.markerDiamond.position.y = 0.95 + Math.sin(performance.now() * 0.004) * 0.16;
      this.markerDiamond.rotation.y += dt * 2.4;
    } else {
      this.predictionMarker.visible = false;
    }

    for (let i = this.enemies.length - 1; i >= 0; i--) {
      const e = this.enemies[i];
      const keep = e.update(
        dt,
        playerPos,
        playerYaw,
        aiMode,
        prediction,
        navGrid,
        physics,
        combat,
        cameraPos
      );
      if (!keep) {
        e.dispose();
        this.enemies.splice(i, 1);
      }
    }
  }

  public clear(): void {
    for (const e of this.enemies) {
      e.dispose();
    }
    this.enemies = [];
    this.predictionMarker.visible = false;
  }
}
