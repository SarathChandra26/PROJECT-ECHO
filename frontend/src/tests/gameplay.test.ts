import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { predictedClassToWorldOffset } from "../enemies/EnemyRobot";
import { MovementRecorder } from "../recording/MovementRecorder";
import { NavGrid } from "../world/NavGrid";

describe("MovementRecorder", () => {
  it("samples at 8 Hz interval, tracks direction labels, and batches uploads", () => {
    const rec = new MovementRecorder();
    rec.startRound("sess-unit", 1, 1);

    const cover = [new THREE.Vector3(10, 0, 0)];
    const s1 = rec.recordStep({
      nowMs: 1000,
      playerPos: new THREE.Vector3(0, 0, 0),
      playerVel: new THREE.Vector3(0, 0, -6),
      moveDirection: 0,
      isSprinting: false,
      isGrounded: true,
      isDodging: false,
      nearestEnemyDist: 18,
      coverPositions: cover,
    });
    expect(s1).not.toBeNull();
    expect(s1?.nearest_cover_dist).toBe(10);

    // Duplicate within <125ms is skipped
    const skipped = rec.recordStep({
      nowMs: 1040,
      playerPos: new THREE.Vector3(0, 0, -0.2),
      playerVel: new THREE.Vector3(0, 0, -6),
      moveDirection: 0,
      isSprinting: false,
      isGrounded: true,
      isDodging: false,
      nearestEnemyDist: 18,
      coverPositions: cover,
    });
    expect(skipped).toBeNull();

    // Next valid sample links previous sample's next_movement_label
    const s2 = rec.recordStep({
      nowMs: 1130,
      playerPos: new THREE.Vector3(-0.7, 0, -0.5),
      playerVel: new THREE.Vector3(-6, 0, 0),
      moveDirection: 2,
      isSprinting: true,
      isGrounded: true,
      isDodging: false,
      nearestEnemyDist: 16,
      coverPositions: cover,
    });
    expect(s2).not.toBeNull();
    expect(s1?.next_movement_label).toBe(2);
    expect(rec.getTotalCollected()).toBe(2);
    expect(rec.drainUploadBatch(2).length).toBe(2);
  });
});

describe("NavGrid A* Pathfinding", () => {
  it("routes around building obstacles instead of cutting through walls", () => {
    const grid = new NavGrid([
      { id: "wall", x: 0, y: 2, z: 0, hx: 6, hy: 2, hz: 1.5 },
    ]);
    const path = grid.findPath(new THREE.Vector3(0, 0, 6), new THREE.Vector3(0, 0, -6));
    expect(path.length).toBeGreaterThan(2);
    for (const wp of path) {
      expect(grid.isBlockedWorld(wp.x, wp.z)).toBe(false);
    }
  });
});

describe("Adaptive AI Direction Projection", () => {
  it("projects predicted local movement into world-space interception offset", () => {
    // At yaw=0 (facing -Z), Forward (0) should project toward -Z
    const fwd = predictedClassToWorldOffset(0, 0, 3.0);
    expect(fwd.z).toBeCloseTo(-3.0, 2);
    expect(fwd.x).toBeCloseTo(0.0, 2);

    // At yaw=0, Right (3) should project toward +X
    const right = predictedClassToWorldOffset(3, 0, 3.0);
    expect(right.x).toBeCloseTo(3.0, 2);
    expect(right.z).toBeCloseTo(0.0, 2);
  });
});
