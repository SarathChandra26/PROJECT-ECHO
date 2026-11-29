import * as THREE from "three";
import type { PhysicsWorld } from "../physics/PhysicsWorld";
import { soundEngine } from "../utils/audio";
import type { PlayerController } from "../player/PlayerController";
import type { FirstPersonCamera } from "../player/FirstPersonCamera";

interface Tracer {
  line: THREE.Line;
  life: number;
}

interface EnemyProjectile {
  mesh: THREE.Mesh;
  pos: THREE.Vector3;
  vel: THREE.Vector3;
  damage: number;
  life: number;
}

interface Particle {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  life: number;
  maxLife: number;
}

export interface EnemyTarget {
  id: string;
  position: THREE.Vector3;
  hitRadius: number;
  hitHeight: number;
  isDead: boolean;
  takeDamage: (dmg: number) => boolean; // returns true if killed
}

export class CombatSystem {
  public ammo = 30;
  public readonly maxAmmo = 30;
  public reserveAmmo = 180;
  public isReloading = false;
  public hitMarkerTimer = 0;

  private reloadTimer = 0;
  private fireCooldown = 0;
  private muzzleLight: THREE.PointLight;
  private muzzleFlashMesh: THREE.Mesh;
  private muzzleFlashTimer = 0;

  private tracers: Tracer[] = [];
  private enemyProjectiles: EnemyProjectile[] = [];
  private particles: Particle[] = [];

  private tracerMat = new THREE.LineBasicMaterial({ color: 0xffe49c, transparent: true, opacity: 0.92 });
  private sparkGeo = new THREE.BoxGeometry(0.08, 0.08, 0.08);
  private sparkMat = new THREE.MeshBasicMaterial({ color: 0xffb347 });
  private plasmaMat = new THREE.MeshBasicMaterial({ color: 0xff3b5c });
  private plasmaGeo = new THREE.SphereGeometry(0.16, 8, 8);
  private explMat = new THREE.MeshBasicMaterial({ color: 0xff6b2b });

  constructor(private scene: THREE.Scene) {
    this.muzzleLight = new THREE.PointLight(0xffb84d, 0, 7);
    this.scene.add(this.muzzleLight);

    this.muzzleFlashMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.12, 6, 6),
      new THREE.MeshBasicMaterial({ color: 0xfff0b3 })
    );
    this.muzzleFlashMesh.visible = false;
    this.scene.add(this.muzzleFlashMesh);
  }

  public reset(): void {
    this.ammo = this.maxAmmo;
    this.reserveAmmo = 180;
    this.isReloading = false;
    this.reloadTimer = 0;
    this.fireCooldown = 0;
    this.hitMarkerTimer = 0;
    this.clearEntities();
  }

  public clearEntities(): void {
    for (const t of this.tracers) {
      this.scene.remove(t.line);
      t.line.geometry.dispose();
    }
    this.tracers = [];

    for (const p of this.enemyProjectiles) {
      this.scene.remove(p.mesh);
    }
    this.enemyProjectiles = [];

    for (const pt of this.particles) {
      this.scene.remove(pt.mesh);
    }
    this.particles = [];
  }

  public startReload(): void {
    if (this.isReloading || this.ammo >= this.maxAmmo || this.reserveAmmo <= 0) return;
    this.isReloading = true;
    this.reloadTimer = 1.35;
    soundEngine.playReload();
  }

  public tryPlayerShoot(
    player: PlayerController,
    camera: FirstPersonCamera,
    physics: PhysicsWorld,
    enemies: EnemyTarget[],
    onEnemyKilled: (enemy: EnemyTarget) => void
  ): boolean {
    if (player.isDead || this.isReloading || this.fireCooldown > 0) return false;
    if (this.ammo <= 0) {
      this.startReload();
      return false;
    }

    this.ammo -= 1;
    this.fireCooldown = 0.135;
    player.notifyShoot();
    soundEngine.playGunshot();
    camera.triggerShake(0.045, 0.08);
    camera.triggerRecoil(0.016);

    const muzzlePos = player.getMuzzleWorldPosition();
    const aimPoint = camera.getAimTarget(physics, 100);
    const shootDir = new THREE.Vector3().subVectors(aimPoint, muzzlePos).normalize();

    // Check world raycast distance first
    const worldHit = physics.raycastWorld(muzzlePos, shootDir, 100, true);
    let bestDist = worldHit.hit ? worldHit.distance : 100;
    let hitPoint = worldHit.point.clone();
    let hitEnemy: EnemyTarget | null = null;

    // Ray-capsule/sphere intersection against active enemies
    for (const e of enemies) {
      if (e.isDead) continue;
      const enemyCenter = new THREE.Vector3(e.position.x, e.position.y + e.hitHeight * 0.55, e.position.z);
      const toEnemy = new THREE.Vector3().subVectors(enemyCenter, muzzlePos);
      const proj = toEnemy.dot(shootDir);
      if (proj < 0 || proj > bestDist) continue;
      const closest = muzzlePos.clone().addScaledVector(shootDir, proj);
      const perpDist = closest.distanceTo(enemyCenter);
      if (perpDist <= e.hitRadius) {
        bestDist = proj;
        hitPoint = closest;
        hitEnemy = e;
      }
    }

    if (hitEnemy) {
      this.hitMarkerTimer = 0.16;
      const killed = hitEnemy.takeDamage(26);
      soundEngine.playImpact(true);
      this.spawnSparks(hitPoint, 7, false);
      if (killed) {
        this.spawnExplosion(hitEnemy.position.clone().add(new THREE.Vector3(0, 1.0, 0)));
        soundEngine.playExplosion();
        camera.triggerShake(0.22, 0.25);
        onEnemyKilled(hitEnemy);
      }
    } else if (worldHit.hit) {
      this.spawnSparks(hitPoint, 5, false);
    }

    // Muzzle flash & tracer line
    this.muzzleLight.position.copy(muzzlePos);
    this.muzzleLight.intensity = 6;
    this.muzzleFlashMesh.position.copy(muzzlePos);
    this.muzzleFlashMesh.visible = true;
    this.muzzleFlashTimer = 0.05;

    const lineGeo = new THREE.BufferGeometry().setFromPoints([muzzlePos, hitPoint]);
    const line = new THREE.Line(lineGeo, this.tracerMat);
    this.scene.add(line);
    this.tracers.push({ line, life: 0.065 });

    if (this.ammo === 0 && this.reserveAmmo > 0) {
      this.startReload();
    }
    return true;
  }

  public spawnEnemyProjectile(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    speed: number,
    damage: number
  ): void {
    const mesh = new THREE.Mesh(this.plasmaGeo, this.plasmaMat);
    mesh.position.copy(origin);
    this.scene.add(mesh);
    this.enemyProjectiles.push({
      mesh,
      pos: origin.clone(),
      vel: direction.clone().normalize().multiplyScalar(speed),
      damage,
      life: 4.0,
    });
  }

  private spawnSparks(pos: THREE.Vector3, count: number, explosion: boolean): void {
    for (let i = 0; i < count; i++) {
      const mesh = new THREE.Mesh(this.sparkGeo, explosion ? this.explMat : this.sparkMat);
      mesh.position.copy(pos);
      if (explosion) mesh.scale.setScalar(2.4);
      this.scene.add(mesh);
      const vel = new THREE.Vector3(
        (Math.random() - 0.5) * (explosion ? 12 : 6),
        Math.random() * (explosion ? 9 : 4.5) + 1.2,
        (Math.random() - 0.5) * (explosion ? 12 : 6)
      );
      this.particles.push({ mesh, vel, life: explosion ? 0.65 : 0.28, maxLife: explosion ? 0.65 : 0.28 });
    }
  }

  public spawnExplosion(pos: THREE.Vector3): void {
    this.spawnSparks(pos, 18, true);
  }

  public update(dt: number, player: PlayerController, physics: PhysicsWorld, camera: FirstPersonCamera): void {
    player.setReloading(this.isReloading);
    this.fireCooldown = Math.max(0, this.fireCooldown - dt);
    this.hitMarkerTimer = Math.max(0, this.hitMarkerTimer - dt);

    if (this.muzzleFlashTimer > 0) {
      this.muzzleFlashTimer -= dt;
      if (this.muzzleFlashTimer <= 0) {
        this.muzzleLight.intensity = 0;
        this.muzzleFlashMesh.visible = false;
      }
    }

    if (this.isReloading) {
      this.reloadTimer -= dt;
      if (this.reloadTimer <= 0) {
        const needed = this.maxAmmo - this.ammo;
        const load = Math.min(needed, this.reserveAmmo);
        this.ammo += load;
        this.reserveAmmo -= load;
        this.isReloading = false;
      }
    }

    // Update tracers
    for (let i = this.tracers.length - 1; i >= 0; i--) {
      this.tracers[i].life -= dt;
      if (this.tracers[i].life <= 0) {
        this.scene.remove(this.tracers[i].line);
        this.tracers[i].line.geometry.dispose();
        this.tracers.splice(i, 1);
      }
    }

    // Update enemy projectiles (check wall collision + player hit)
    const playerCenter = new THREE.Vector3(player.position.x, player.position.y + 1.0, player.position.z);
    for (let i = this.enemyProjectiles.length - 1; i >= 0; i--) {
      const p = this.enemyProjectiles[i];
      p.life -= dt;
      const stepDist = p.vel.length() * dt;
      const dir = p.vel.clone().normalize();
      const wallHit = physics.raycastWorld(p.pos, dir, stepDist + 0.15, true);

      if (wallHit.hit) {
        this.spawnSparks(wallHit.point, 4, false);
        this.scene.remove(p.mesh);
        this.enemyProjectiles.splice(i, 1);
        continue;
      }

      p.pos.addScaledVector(p.vel, dt);
      p.mesh.position.copy(p.pos);

      if (!player.isDead && p.pos.distanceTo(playerCenter) < 0.72) {
        player.takeDamage(p.damage);
        camera.triggerShake(0.18, 0.2);
        this.spawnSparks(p.pos, 6, false);
        this.scene.remove(p.mesh);
        this.enemyProjectiles.splice(i, 1);
        continue;
      }

      if (p.life <= 0) {
        this.scene.remove(p.mesh);
        this.enemyProjectiles.splice(i, 1);
      }
    }

    // Update particles
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const pt = this.particles[i];
      pt.life -= dt;
      pt.vel.y -= 14 * dt;
      pt.mesh.position.addScaledVector(pt.vel, dt);
      const scale = Math.max(0.05, pt.life / pt.maxLife);
      pt.mesh.scale.setScalar(scale);
      if (pt.life <= 0) {
        this.scene.remove(pt.mesh);
        this.particles.splice(i, 1);
      }
    }
  }
}
