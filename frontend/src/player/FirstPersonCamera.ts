import * as THREE from "three";
import type { PhysicsWorld } from "../physics/PhysicsWorld";

export class FirstPersonCamera {
  public camera: THREE.PerspectiveCamera;
  public yaw = 0; // radians, 0 faces -Z
  public pitch = 0.0;
  public sensitivity = 0.0022;

  private shakeTimer = 0;
  private shakeIntensity = 0;
  private recoilPitch = 0;
  private bobTime = 0;
  private currentBobY = 0;

  constructor(aspect: number) {
    // Near plane 0.04 ensures 1st-person rifle & soldier arms never clip
    this.camera = new THREE.PerspectiveCamera(72, aspect, 0.04, 240);
  }

  public setAspect(aspect: number): void {
    this.camera.aspect = aspect;
    this.camera.updateProjectionMatrix();
  }

  public setSensitivity(sens: number): void {
    this.sensitivity = 0.0008 + sens * 0.0028;
  }

  public applyMouseDelta(dx: number, dy: number): void {
    this.yaw -= dx * this.sensitivity;
    this.pitch = THREE.MathUtils.clamp(this.pitch - dy * this.sensitivity, -1.35, 1.35);
  }

  public adjustZoom(deltaY: number): void {
    // Slight tactical FOV zoom adjustment on scroll wheel (54°..80°)
    this.camera.fov = THREE.MathUtils.clamp(this.camera.fov + deltaY * 0.015, 54, 80);
    this.camera.updateProjectionMatrix();
  }

  public triggerShake(intensity = 0.08, duration = 0.12): void {
    this.shakeIntensity = Math.max(this.shakeIntensity, intensity);
    this.shakeTimer = Math.max(this.shakeTimer, duration);
  }

  public triggerRecoil(amount = 0.018): void {
    this.recoilPitch = Math.min(0.12, this.recoilPitch + amount);
  }

  public getForwardXZ(): THREE.Vector3 {
    return new THREE.Vector3(-Math.sin(this.yaw), 0, -Math.cos(this.yaw)).normalize();
  }

  public getRightXZ(): THREE.Vector3 {
    return new THREE.Vector3(Math.cos(this.yaw), 0, -Math.sin(this.yaw)).normalize();
  }

  public getAimTarget(physics: PhysicsWorld, maxRange = 110): THREE.Vector3 {
    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    const hit = physics.raycastWorld(this.camera.position, dir, maxRange, true);
    return hit.point;
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    horizSpeed: number,
    isGrounded: boolean,
    isSprinting: boolean
  ): void {
    // Smooth recoil recovery
    this.recoilPitch = THREE.MathUtils.lerp(this.recoilPitch, 0, Math.min(1, dt * 14));

    // Subtle soldier head-bob when moving on ground
    if (isGrounded && horizSpeed > 0.6) {
      this.bobTime += dt * (isSprinting ? 13.5 : 9.0);
      this.currentBobY = THREE.MathUtils.lerp(
        this.currentBobY,
        Math.sin(this.bobTime) * (isSprinting ? 0.055 : 0.032),
        Math.min(1, dt * 16)
      );
    } else {
      this.currentBobY = THREE.MathUtils.lerp(this.currentBobY, 0, Math.min(1, dt * 10));
    }

    const eyeHeight = 1.66 + this.currentBobY;
    this.camera.position.set(playerPos.x, playerPos.y + eyeHeight, playerPos.z);

    if (this.shakeTimer > 0) {
      this.shakeTimer = Math.max(0, this.shakeTimer - dt);
      const decay = this.shakeTimer > 0 ? this.shakeIntensity : 0;
      this.camera.position.x += (Math.random() - 0.5) * decay;
      this.camera.position.y += (Math.random() - 0.5) * decay;
    } else {
      this.shakeIntensity = 0;
    }

    const euler = new THREE.Euler(
      THREE.MathUtils.clamp(this.pitch + this.recoilPitch, -1.4, 1.4),
      this.yaw,
      0,
      "YXZ"
    );
    this.camera.quaternion.setFromEuler(euler);
  }
}
