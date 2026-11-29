import type * as THREE from "three";
import type { MovementClassIndex, MovementSample } from "../utils/types";

export class MovementRecorder {
  public readonly sampleIntervalMs = 125; // 8 Hz sampling
  private lastSampleTimeMs = -9999;
  private pendingUpload: MovementSample[] = [];
  private recentBuffer: MovementSample[] = [];
  private allRoundSamples: MovementSample[] = [];
  private classCounts = new Array<number>(9).fill(0);

  public sessionId = "";
  public roundId: number | undefined;
  public roundNumber = 1;
  public lastObservedDirection: MovementClassIndex = 8;

  public startRound(sessionId: string, roundNumber: number, roundId?: number): void {
    this.sessionId = sessionId;
    this.roundNumber = roundNumber;
    this.roundId = roundId;
    this.lastSampleTimeMs = -9999;
    this.pendingUpload = [];
    this.recentBuffer = [];
    this.allRoundSamples = [];
    this.classCounts.fill(0);
    this.lastObservedDirection = 8;
  }

  public recordStep(params: {
    nowMs: number;
    playerPos: THREE.Vector3;
    playerVel: THREE.Vector3;
    moveDirection: MovementClassIndex;
    isSprinting: boolean;
    isGrounded: boolean;
    isDodging: boolean;
    nearestEnemyDist: number;
    coverPositions: THREE.Vector3[];
  }): MovementSample | null {
    if (params.nowMs - this.lastSampleTimeMs < this.sampleIntervalMs) {
      return null;
    }
    this.lastSampleTimeMs = params.nowMs;

    let nearestCoverDist = 60.0;
    for (const c of params.coverPositions) {
      const dx = c.x - params.playerPos.x;
      const dz = c.z - params.playerPos.z;
      const d = Math.hypot(dx, dz);
      if (d < nearestCoverDist) nearestCoverDist = d;
    }

    const speed = Math.hypot(params.playerVel.x, params.playerVel.z);
    const sample: MovementSample = {
      session_id: this.sessionId || "local-session",
      round_id: this.roundId,
      round_number: this.roundNumber,
      timestamp_ms: Math.round(params.nowMs),
      pos_x: Number(params.playerPos.x.toFixed(3)),
      pos_z: Number(params.playerPos.z.toFixed(3)),
      move_x: Number(params.playerVel.x.toFixed(3)),
      move_z: Number(params.playerVel.z.toFixed(3)),
      velocity: Number(speed.toFixed(3)),
      move_direction: params.moveDirection,
      sprint_state: params.isSprinting ? 1 : 0,
      jump_state: params.isGrounded ? 0 : 1,
      dodge_state: params.isDodging ? 1 : 0,
      nearest_enemy_dist: Number(Math.min(120, params.nearestEnemyDist).toFixed(3)),
      nearest_cover_dist: Number(Math.min(120, nearestCoverDist).toFixed(3)),
    };

    // Link previous sample's next_movement_label chronologically
    if (this.allRoundSamples.length > 0) {
      this.allRoundSamples[this.allRoundSamples.length - 1].next_movement_label = sample.move_direction;
    }

    this.lastObservedDirection = sample.move_direction;
    this.classCounts[sample.move_direction] += 1;
    this.allRoundSamples.push(sample);
    this.pendingUpload.push(sample);
    this.recentBuffer.push(sample);
    if (this.recentBuffer.length > 30) {
      this.recentBuffer.shift();
    }

    return sample;
  }

  public drainUploadBatch(minBatchSize = 1): MovementSample[] {
    if (this.pendingUpload.length < minBatchSize) return [];
    const batch = this.pendingUpload.slice();
    this.pendingUpload = [];
    return batch;
  }

  public requeueBatch(batch: MovementSample[]): void {
    if (batch.length === 0) return;
    const combined = [...batch, ...this.pendingUpload];
    this.pendingUpload = combined.slice(-3000);
  }

  public getAllSamples(): MovementSample[] {
    return this.allRoundSamples.slice();
  }

  public getRecentSequence(maxLen = 20): MovementSample[] {
    return this.recentBuffer.slice(-maxLen);
  }

  public getTotalCollected(): number {
    return this.allRoundSamples.length;
  }

  public getClassCounts(): number[] {
    return this.classCounts.slice();
  }
}
