import RAPIER from "@dimforge/rapier3d-compat";
import * as THREE from "three";
import type { ColliderBox } from "../utils/types";

export interface RayHitResult {
  hit: boolean;
  distance: number;
  point: THREE.Vector3;
  normal: THREE.Vector3;
  colliderHandle?: number;
}

export class PhysicsWorld {
  public world!: RAPIER.World;
  public playerBody!: RAPIER.RigidBody;
  public playerCollider!: RAPIER.Collider;
  public characterController!: RAPIER.KinematicCharacterController;

  private staticHandles = new Map<number, string>();
  private initialized = false;

  public async init(colliders: ColliderBox[], spawnPos: THREE.Vector3): Promise<void> {
    if (!this.initialized) {
      await RAPIER.init();
      this.initialized = true;
    }

    this.staticHandles.clear();
    this.world = new RAPIER.World({ x: 0.0, y: -22.0, z: 0.0 });

    // Ground plane collider (y = 0 top surface)
    const groundBody = this.world.createRigidBody(RAPIER.RigidBodyDesc.fixed().setTranslation(0, -0.5, 0));
    const groundCol = this.world.createCollider(RAPIER.ColliderDesc.cuboid(80, 0.5, 80), groundBody);
    this.staticHandles.set(groundCol.handle, "ground");

    // Static world obstacles
    for (const box of colliders) {
      const bodyDesc = RAPIER.RigidBodyDesc.fixed().setTranslation(box.x, box.y, box.z);
      const body = this.world.createRigidBody(bodyDesc);
      const colDesc = RAPIER.ColliderDesc.cuboid(box.hx, box.hy, box.hz);
      const col = this.world.createCollider(colDesc, body);
      this.staticHandles.set(col.handle, box.id);
    }

    // Player kinematic body + capsule (halfHeight 0.55, radius 0.38 -> total height ~1.86m)
    const pBodyDesc = RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(
      spawnPos.x,
      spawnPos.y + 0.95,
      spawnPos.z
    );
    this.playerBody = this.world.createRigidBody(pBodyDesc);
    this.playerCollider = this.world.createCollider(
      RAPIER.ColliderDesc.capsule(0.55, 0.38),
      this.playerBody
    );

    this.characterController = this.world.createCharacterController(0.03);
    this.characterController.enableAutostep(0.35, 0.25, true);
    this.characterController.enableSnapToGround(0.35);
    this.characterController.setSlideEnabled(true);
  }

  public resetPlayerPosition(pos: THREE.Vector3): void {
    if (!this.playerBody) return;
    this.playerBody.setNextKinematicTranslation({ x: pos.x, y: pos.y + 0.95, z: pos.z });
    this.world.step();
  }

  public movePlayer(desiredDelta: THREE.Vector3): { position: THREE.Vector3; grounded: boolean } {
    this.characterController.computeColliderMovement(this.playerCollider, {
      x: desiredDelta.x,
      y: desiredDelta.y,
      z: desiredDelta.z,
    });
    const corrected = this.characterController.computedMovement();
    const cur = this.playerBody.translation();
    const next = {
      x: cur.x + corrected.x,
      y: Math.max(0.93, cur.y + corrected.y),
      z: cur.z + corrected.z,
    };
    this.playerBody.setNextKinematicTranslation(next);
    this.world.step();

    const finalPos = this.playerBody.translation();
    const grounded = this.characterController.computedGrounded() || finalPos.y <= 0.96;
    return {
      position: new THREE.Vector3(finalPos.x, Math.max(0, finalPos.y - 0.93), finalPos.z),
      grounded,
    };
  }

  public raycastWorld(
    origin: THREE.Vector3,
    direction: THREE.Vector3,
    maxDistance: number,
    ignorePlayer = true
  ): RayHitResult {
    const ray = new RAPIER.Ray(
      { x: origin.x, y: origin.y, z: origin.z },
      { x: direction.x, y: direction.y, z: direction.z }
    );
    const exclude = ignorePlayer ? this.playerCollider : undefined;
    const hit = this.world.castRayAndGetNormal(ray, maxDistance, true, undefined, undefined, exclude);
    if (!hit) {
      return {
        hit: false,
        distance: maxDistance,
        point: origin.clone().addScaledVector(direction, maxDistance),
        normal: new THREE.Vector3(0, 1, 0),
      };
    }
    const point = origin.clone().addScaledVector(direction, hit.timeOfImpact);
    const normal = new THREE.Vector3(hit.normal.x, hit.normal.y, hit.normal.z);
    return {
      hit: true,
      distance: hit.timeOfImpact,
      point,
      normal,
      colliderHandle: hit.collider.handle,
    };
  }

  public hasLineOfSight(from: THREE.Vector3, to: THREE.Vector3): boolean {
    const diff = new THREE.Vector3().subVectors(to, from);
    const dist = diff.length();
    if (dist < 0.25) return true;
    diff.normalize();
    const hit = this.raycastWorld(from, diff, dist - 0.35, true);
    return !hit.hit;
  }

  public dispose(): void {
    try {
      if (this.characterController && this.world) {
        this.world.removeCharacterController(this.characterController);
      }
      this.world?.free();
    } catch {
      // Ignore double-free on shutdown
    }
  }
}
