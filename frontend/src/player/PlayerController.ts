import * as THREE from "three";
import type { PhysicsWorld } from "../physics/PhysicsWorld";
import type { AssetManager } from "../utils/assets";
import { soundEngine } from "../utils/audio";
import type { MovementClassIndex } from "../utils/types";
import type { FirstPersonCamera } from "./FirstPersonCamera";

export class PlayerController {
  public position = new THREE.Vector3(-4, 0, 4);
  public velocity = new THREE.Vector3();
  public health = 100;
  public maxHealth = 100;
  public stamina = 100;
  public maxStamina = 100;
  public isGrounded = true;
  public isSprinting = false;
  public isDodging = false;
  public isDead = false;
  public currentDirectionClass: MovementClassIndex = 8;

  private viewmodelPivot = new THREE.Group();
  private rifleRig = new THREE.Group();
  private muzzlePoint = new THREE.Object3D();

  private keys = new Set<string>();
  private verticalVel = 0;
  private dodgeTimer = 0;
  private dodgeCooldown = 0;
  private dodgeDir = new THREE.Vector3();
  private footstepTimer = 0;
  private recoilKickZ = 0;
  private recoilRotX = 0;
  private swayTime = 0;
  private reloadTilt = 0;
  private isReloadAnim = false;

  private readonly walkSpeed = 6.5;
  private readonly sprintSpeed = 10.2;
  private readonly dodgeSpeed = 16.0;
  private readonly jumpVelocity = 8.6;

  constructor(camera: THREE.PerspectiveCamera, assets: AssetManager) {
    this.buildFirstPersonSoldierViewmodel(assets);
    camera.add(this.viewmodelPivot);
  }

  /**
   * Builds a high-detail First-Person Soldier Arms + Assault Rifle viewmodel
   * mounted cleanly to the FPS camera.
   */
  private buildFirstPersonSoldierViewmodel(assets: AssetManager): void {
    this.viewmodelPivot.position.set(0.24, -0.23, -0.44);
    this.viewmodelPivot.add(this.rifleRig);

    const sleeveMat = new THREE.MeshStandardMaterial({
      color: 0x263129, // tactical soldier olive-charcoal
      roughness: 0.72,
      metalness: 0.15,
    });
    const armorMat = new THREE.MeshStandardMaterial({
      color: 0x1b2128,
      roughness: 0.42,
      metalness: 0.72,
    });
    const gloveMat = new THREE.MeshStandardMaterial({
      color: 0x15181d,
      roughness: 0.85,
      metalness: 0.1,
    });
    const gunMetalMat = new THREE.MeshStandardMaterial({
      color: 0x202731,
      roughness: 0.34,
      metalness: 0.85,
    });
    const cyanGlowMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff });

    // Load & orient real CC0 AR_1 rifle so barrel points strictly along -Z
    const rawGun = assets.cloneModel("weapon");
    if (rawGun) {
      rawGun.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(rawGun);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);

      // Center raw gun then scale longest axis to ~0.72m
      const maxDim = Math.max(size.x, size.y, size.z, 0.001);
      const scale = 0.72 / maxDim;
      rawGun.scale.multiplyScalar(scale);
      rawGun.updateMatrixWorld(true);

      const sBox = new THREE.Box3().setFromObject(rawGun);
      const sCenter = new THREE.Vector3();
      const sSize = new THREE.Vector3();
      sBox.getCenter(sCenter);
      sBox.getSize(sSize);
      rawGun.position.sub(sCenter);

      // Re-color flat yellow/bright parts to sleek dark tactical gunmetal while keeping details
      rawGun.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.castShadow = false;
          m.receiveShadow = false;
          const mat = m.material as THREE.MeshStandardMaterial;
          if (mat && mat.color) {
            // Keep dark barrels dark, tone overly bright diffuse into gunmetal
            const lum = mat.color.r * 0.3 + mat.color.g * 0.59 + mat.color.b * 0.11;
            if (lum > 0.55) {
              m.material = gunMetalMat;
            } else {
              mat.metalness = 0.75;
              mat.roughness = 0.38;
            }
          }
        }
      });

      const gunHolder = new THREE.Group();
      gunHolder.add(rawGun);
      // AR_1 longest axis is X -> rotate +90deg around Y so +X points along -Z (forward into screen)
      if (sSize.x >= sSize.z && sSize.x >= sSize.y) {
        gunHolder.rotation.y = Math.PI / 2;
      }
      this.rifleRig.add(gunHolder);
    } else {
      // Tactical rifle procedural fallback
      const receiver = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.12, 0.54), gunMetalMat);
      const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.02, 0.36, 10), armorMat);
      barrel.rotation.x = Math.PI / 2;
      barrel.position.set(0, 0.02, -0.4);
      this.rifleRig.add(receiver, barrel);
    }

    // Tactical Holo Reflex Sight + Glowing Cyan Reticle Dot & Side Ammo Strip
    const sightHousing = new THREE.Mesh(new THREE.BoxGeometry(0.044, 0.036, 0.07), armorMat);
    sightHousing.position.set(0, 0.088, -0.02);
    const reticleDot = new THREE.Mesh(new THREE.SphereGeometry(0.004, 6, 6), cyanGlowMat);
    reticleDot.position.set(0, 0.095, -0.02);
    const sideLed = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.012, 0.12), cyanGlowMat);
    sideLed.position.set(-0.036, 0.03, -0.04);
    this.rifleRig.add(sightHousing, reticleDot, sideLed);

    // Right Soldier Arm + Forearm Armor + Gloved Trigger Hand
    const rightForearm = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.05, 0.36, 10), sleeveMat);
    rightForearm.rotation.set(Math.PI * 0.42, 0, -0.18);
    rightForearm.position.set(0.07, -0.11, 0.23);
    const rightArmor = new THREE.Mesh(new THREE.BoxGeometry(0.078, 0.042, 0.2), armorMat);
    rightArmor.rotation.set(-0.22, -0.15, 0);
    rightArmor.position.set(0.06, -0.08, 0.2);
    const rightHand = new THREE.Mesh(new THREE.BoxGeometry(0.062, 0.065, 0.085), gloveMat);
    rightHand.position.set(0.0, -0.045, 0.07);
    this.rifleRig.add(rightForearm, rightArmor, rightHand);

    // Left Soldier Arm + Forearm Armor + Gloved Support Hand on Handguard
    const leftForearm = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.048, 0.42, 10), sleeveMat);
    leftForearm.rotation.set(Math.PI * 0.36, -0.52, 0.24);
    leftForearm.position.set(-0.14, -0.12, 0.05);
    const leftArmor = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.04, 0.18), armorMat);
    leftArmor.rotation.set(-0.3, 0.45, 0);
    leftArmor.position.set(-0.11, -0.09, -0.01);
    const leftHand = new THREE.Mesh(new THREE.BoxGeometry(0.064, 0.055, 0.09), gloveMat);
    leftHand.position.set(-0.01, -0.03, -0.16);
    this.rifleRig.add(leftForearm, leftArmor, leftHand);

    // Barrel muzzle origin for tracers & muzzle flash
    this.muzzlePoint.position.set(0, 0.025, -0.44);
    this.rifleRig.add(this.muzzlePoint);
  }

  public setKey(code: string, down: boolean): void {
    if (down) this.keys.add(code);
    else this.keys.delete(code);
  }

  public clearKeys(): void {
    this.keys.clear();
  }

  public triggerDodge(camera: FirstPersonCamera): void {
    if (this.isDead || this.isDodging || this.dodgeCooldown > 0 || this.stamina < 22) return;
    const { moveWorld } = this.computeInputVector(camera);
    const dir = moveWorld.lengthSq() > 0.01 ? moveWorld.clone().normalize() : camera.getForwardXZ();
    this.dodgeDir.copy(dir);
    this.isDodging = true;
    this.dodgeTimer = 0.28;
    this.dodgeCooldown = 0.72;
    this.stamina = Math.max(0, this.stamina - 22);
    soundEngine.playDodge();
  }

  public triggerJump(): void {
    if (this.isDead || !this.isGrounded) return;
    this.verticalVel = this.jumpVelocity;
    this.isGrounded = false;
  }

  public notifyShoot(): void {
    this.recoilKickZ = 0.065;
    this.recoilRotX = 0.075;
  }

  public setReloading(reloading: boolean): void {
    this.isReloadAnim = reloading;
  }

  public takeDamage(amount: number): void {
    if (this.isDead || this.isDodging) return;
    this.health = Math.max(0, this.health - amount);
    soundEngine.playPlayerHit();
    if (this.health <= 0) {
      this.isDead = true;
    }
  }

  public reset(spawnPos: THREE.Vector3, physics: PhysicsWorld): void {
    this.position.copy(spawnPos);
    this.velocity.set(0, 0, 0);
    this.verticalVel = 0;
    this.health = this.maxHealth;
    this.stamina = this.maxStamina;
    this.isGrounded = true;
    this.isSprinting = false;
    this.isDodging = false;
    this.isDead = false;
    this.dodgeTimer = 0;
    this.dodgeCooldown = 0;
    this.recoilKickZ = 0;
    this.recoilRotX = 0;
    this.reloadTilt = 0;
    this.isReloadAnim = false;
    this.currentDirectionClass = 8;
    this.keys.clear();
    physics.resetPlayerPosition(spawnPos);
  }

  public getMuzzleWorldPosition(): THREE.Vector3 {
    const out = new THREE.Vector3();
    this.muzzlePoint.getWorldPosition(out);
    if (out.lengthSq() < 0.001) {
      return new THREE.Vector3(this.position.x, this.position.y + 1.55, this.position.z);
    }
    return out;
  }

  private computeInputVector(camera: FirstPersonCamera): {
    moveWorld: THREE.Vector3;
    dirClass: MovementClassIndex;
  } {
    const fwd =
      (this.keys.has("KeyW") || this.keys.has("ArrowUp") ? 1 : 0) -
      (this.keys.has("KeyS") || this.keys.has("ArrowDown") ? 1 : 0);
    const right =
      (this.keys.has("KeyD") || this.keys.has("ArrowRight") ? 1 : 0) -
      (this.keys.has("KeyA") || this.keys.has("ArrowLeft") ? 1 : 0);

    let dirClass: MovementClassIndex = 8;
    if (fwd === 1 && right === 0) dirClass = 0;
    else if (fwd === -1 && right === 0) dirClass = 1;
    else if (fwd === 0 && right === -1) dirClass = 2;
    else if (fwd === 0 && right === 1) dirClass = 3;
    else if (fwd === 1 && right === -1) dirClass = 4;
    else if (fwd === 1 && right === 1) dirClass = 5;
    else if (fwd === -1 && right === -1) dirClass = 6;
    else if (fwd === -1 && right === 1) dirClass = 7;

    const camFwd = camera.getForwardXZ();
    const camRight = camera.getRightXZ();
    const moveWorld = new THREE.Vector3()
      .addScaledVector(camFwd, fwd)
      .addScaledVector(camRight, right);
    if (moveWorld.lengthSq() > 0.001) moveWorld.normalize();

    return { moveWorld, dirClass };
  }

  public update(dt: number, camera: FirstPersonCamera, physics: PhysicsWorld): void {
    if (this.isDead) return;

    this.dodgeCooldown = Math.max(0, this.dodgeCooldown - dt);

    const { moveWorld, dirClass } = this.computeInputVector(camera);
    this.currentDirectionClass = dirClass;

    const shiftHeld = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight");
    const moving = moveWorld.lengthSq() > 0.01;
    this.isSprinting = shiftHeld && moving && !this.isDodging && this.stamina > 3;

    if (this.isSprinting) {
      this.stamina = Math.max(0, this.stamina - 18 * dt);
    } else if (!this.isDodging) {
      this.stamina = Math.min(this.maxStamina, this.stamina + 14 * dt);
    }

    const horizVel = new THREE.Vector3();
    if (this.isDodging) {
      this.dodgeTimer -= dt;
      horizVel.copy(this.dodgeDir).multiplyScalar(this.dodgeSpeed);
      if (this.dodgeTimer <= 0) this.isDodging = false;
    } else if (moving) {
      const speed = this.isSprinting ? this.sprintSpeed : this.walkSpeed;
      horizVel.copy(moveWorld).multiplyScalar(speed);
    }

    this.verticalVel -= 22.0 * dt;
    const desiredDelta = new THREE.Vector3(
      horizVel.x * dt,
      this.verticalVel * dt,
      horizVel.z * dt
    );

    const prevPos = this.position.clone();
    const res = physics.movePlayer(desiredDelta);
    this.position.copy(res.position);
    this.isGrounded = res.grounded;
    if (this.isGrounded && this.verticalVel < 0) {
      this.verticalVel = -0.5;
    }

    if (dt > 0.0001) {
      this.velocity.subVectors(this.position, prevPos).divideScalar(dt);
      this.velocity.y = 0;
    }

    const speedHoriz = Math.hypot(this.velocity.x, this.velocity.z);
    if (this.isGrounded && speedHoriz > 1.5 && !this.isDodging) {
      this.footstepTimer -= dt;
      if (this.footstepTimer <= 0) {
        soundEngine.playFootstep(this.isSprinting);
        this.footstepTimer = this.isSprinting ? 0.3 : 0.44;
      }
    }

    // Animate 1st-person Soldier Weapon Viewmodel (bob, recoil, reload tilt)
    this.recoilKickZ = THREE.MathUtils.lerp(this.recoilKickZ, 0, Math.min(1, dt * 16));
    this.recoilRotX = THREE.MathUtils.lerp(this.recoilRotX, 0, Math.min(1, dt * 14));
    this.reloadTilt = THREE.MathUtils.lerp(this.reloadTilt, this.isReloadAnim ? 1 : 0, Math.min(1, dt * 10));

    this.swayTime += dt * (speedHoriz > 0.8 ? (this.isSprinting ? 12.5 : 8.5) : 1.6);
    const bobX = speedHoriz > 0.8 ? Math.cos(this.swayTime * 0.5) * 0.014 : Math.sin(this.swayTime) * 0.003;
    const bobY = speedHoriz > 0.8 ? Math.abs(Math.sin(this.swayTime)) * -0.012 : Math.cos(this.swayTime) * 0.0025;

    this.rifleRig.position.set(
      bobX,
      bobY - this.reloadTilt * 0.14,
      this.recoilKickZ
    );
    this.rifleRig.rotation.set(
      this.recoilRotX - this.reloadTilt * 0.55,
      this.reloadTilt * 0.45,
      this.reloadTilt * 0.25
    );
  }
}
