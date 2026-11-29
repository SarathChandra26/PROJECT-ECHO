import * as THREE from "three";
import type { ColliderBox } from "../utils/types";

interface GridNode {
  gx: number;
  gz: number;
  g: number;
  f: number;
  parent: number;
}

/**
 * 2D A* navigation grid over the 140m x 140m industrial city.
 * Ensures enemies route cleanly around buildings, containers, and barriers.
 */
export class NavGrid {
  public readonly minCoord = -68;
  public readonly maxCoord = 68;
  public readonly cellSize = 2.0;
  public readonly cols: number;
  public readonly rows: number;
  private blocked: Uint8Array;

  constructor(colliders: ColliderBox[], padding = 0.85) {
    this.cols = Math.ceil((this.maxCoord - this.minCoord) / this.cellSize);
    this.rows = this.cols;
    this.blocked = new Uint8Array(this.cols * this.rows);

    for (let gz = 0; gz < this.rows; gz++) {
      for (let gx = 0; gx < this.cols; gx++) {
        const wx = this.minCoord + (gx + 0.5) * this.cellSize;
        const wz = this.minCoord + (gz + 0.5) * this.cellSize;
        for (const box of colliders) {
          // Ignore overhead roofs/trusses above 3m and ground
          if (box.y - box.hy > 2.6 || box.y + box.hy < 0.2) continue;
          if (
            Math.abs(wx - box.x) <= box.hx + padding &&
            Math.abs(wz - box.z) <= box.hz + padding
          ) {
            this.blocked[gz * this.cols + gx] = 1;
            break;
          }
        }
      }
    }
  }

  private worldToGrid(x: number, z: number): [number, number] {
    const gx = Math.max(0, Math.min(this.cols - 1, Math.floor((x - this.minCoord) / this.cellSize)));
    const gz = Math.max(0, Math.min(this.rows - 1, Math.floor((z - this.minCoord) / this.cellSize)));
    return [gx, gz];
  }

  private gridToWorld(gx: number, gz: number): THREE.Vector3 {
    return new THREE.Vector3(
      this.minCoord + (gx + 0.5) * this.cellSize,
      0,
      this.minCoord + (gz + 0.5) * this.cellSize
    );
  }

  private findNearestOpen(gx: number, gz: number): [number, number] {
    if (this.blocked[gz * this.cols + gx] === 0) return [gx, gz];
    for (let r = 1; r <= 5; r++) {
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          const nx = gx + dx;
          const nz = gz + dz;
          if (nx >= 0 && nx < this.cols && nz >= 0 && nz < this.rows) {
            if (this.blocked[nz * this.cols + nx] === 0) return [nx, nz];
          }
        }
      }
    }
    return [gx, gz];
  }

  public isBlockedWorld(x: number, z: number): boolean {
    const [gx, gz] = this.worldToGrid(x, z);
    return this.blocked[gz * this.cols + gx] === 1;
  }

  public findPath(start: THREE.Vector3, goal: THREE.Vector3, maxExpanded = 450): THREE.Vector3[] {
    const [sx0, sz0] = this.worldToGrid(start.x, start.z);
    const [gx0, gz0] = this.worldToGrid(goal.x, goal.z);
    const [sx, sz] = this.findNearestOpen(sx0, sz0);
    const [gx, gz] = this.findNearestOpen(gx0, gz0);

    if (sx === gx && sz === gz) return [goal.clone()];

    const total = this.cols * this.rows;
    const gScore = new Float32Array(total).fill(1e9);
    const closed = new Uint8Array(total);
    const nodes: GridNode[] = [];
    const open: number[] = [];

    const startIdx = sz * this.cols + sx;
    gScore[startIdx] = 0;
    nodes.push({
      gx: sx,
      gz: sz,
      g: 0,
      f: Math.hypot(gx - sx, gz - sz),
      parent: -1,
    });
    open.push(0);

    const dirs = [
      [1, 0, 1],
      [-1, 0, 1],
      [0, 1, 1],
      [0, -1, 1],
      [1, 1, 1.414],
      [-1, 1, 1.414],
      [1, -1, 1.414],
      [-1, -1, 1.414],
    ];

    let bestNodeIdx = 0;
    let bestH = Math.hypot(gx - sx, gz - sz);
    let expanded = 0;

    while (open.length > 0 && expanded < maxExpanded) {
      let minPos = 0;
      for (let i = 1; i < open.length; i++) {
        if (nodes[open[i]].f < nodes[open[minPos]].f) minPos = i;
      }
      const curNodeIdx = open[minPos];
      open.splice(minPos, 1);

      const cur = nodes[curNodeIdx];
      const curCell = cur.gz * this.cols + cur.gx;
      if (closed[curCell]) continue;
      closed[curCell] = 1;
      expanded++;

      const hCur = Math.hypot(gx - cur.gx, gz - cur.gz);
      if (hCur < bestH) {
        bestH = hCur;
        bestNodeIdx = curNodeIdx;
      }

      if (cur.gx === gx && cur.gz === gz) {
        bestNodeIdx = curNodeIdx;
        break;
      }

      for (const [dx, dz, cost] of dirs) {
        const nx = cur.gx + dx;
        const nz = cur.gz + dz;
        if (nx < 0 || nx >= this.cols || nz < 0 || nz >= this.rows) continue;
        const nCell = nz * this.cols + nx;
        if (closed[nCell] || this.blocked[nCell]) continue;
        // Prevent corner-cutting through diagonal obstacles
        if (dx !== 0 && dz !== 0) {
          if (this.blocked[cur.gz * this.cols + nx] || this.blocked[nz * this.cols + cur.gx]) {
            continue;
          }
        }
        const tentativeG = cur.g + cost;
        if (tentativeG < gScore[nCell]) {
          gScore[nCell] = tentativeG;
          const h = Math.hypot(gx - nx, gz - nz);
          const idx = nodes.length;
          nodes.push({ gx: nx, gz: nz, g: tentativeG, f: tentativeG + h, parent: curNodeIdx });
          open.push(idx);
        }
      }
    }

    const path: THREE.Vector3[] = [];
    let trace = bestNodeIdx;
    while (trace !== -1) {
      const n = nodes[trace];
      if (n.parent !== -1) {
        path.push(this.gridToWorld(n.gx, n.gz));
      }
      trace = n.parent;
    }
    path.reverse();
    if (path.length === 0) path.push(goal.clone());
    return path;
  }
}
