import * as THREE from "three";
import { COIN_LOCATIONS, type CoinLocation } from "../utils/types";
import { soundEngine } from "../utils/audio";

interface CoinEntity {
  info: CoinLocation;
  group: THREE.Group;
  disc: THREE.Mesh;
  ring: THREE.Mesh;
  collected: boolean;
}

function createCoinBadgeTexture(id: number): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "rgba(8, 14, 24, 0.85)";
  ctx.strokeStyle = "#ffd166";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(6, 6, 116, 52, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#ffd166";
  ctx.font = "bold 30px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(`C${id}`, 64, 34);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Manages the 20 numbered Energy Coins (C1..C20) across the city map.
 */
export class CoinManager {
  private coins: CoinEntity[] = [];
  public collectedCount = 0;
  public readonly totalCoins = COIN_LOCATIONS.length;
  public collectedOrder: number[] = [];

  private discGeo = new THREE.CylinderGeometry(0.45, 0.45, 0.12, 20);
  private ringGeo = new THREE.TorusGeometry(0.62, 0.05, 8, 24);
  private discMat = new THREE.MeshStandardMaterial({
    color: 0xffd166,
    emissive: 0xffa600,
    emissiveIntensity: 1.8,
    metalness: 0.75,
    roughness: 0.2,
  });
  private ringMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff });

  constructor(private scene: THREE.Scene) {}

  public spawnAll(): void {
    this.clear();
    this.collectedCount = 0;
    this.collectedOrder = [];

    for (const info of COIN_LOCATIONS) {
      const group = new THREE.Group();
      group.position.set(info.x, 1.05, info.z);

      const disc = new THREE.Mesh(this.discGeo, this.discMat);
      disc.rotation.x = Math.PI / 2;

      const ring = new THREE.Mesh(this.ringGeo, this.ringMat);

      const spriteMat = new THREE.SpriteMaterial({
        map: createCoinBadgeTexture(info.id),
        transparent: true,
        depthTest: false,
      });
      const badge = new THREE.Sprite(spriteMat);
      badge.scale.set(1.25, 0.62, 1);
      badge.position.set(0, 1.05, 0);

      group.add(disc, ring, badge);
      this.scene.add(group);
      this.coins.push({ info, group, disc, ring, collected: false });
    }
  }

  public update(
    dt: number,
    playerPos: THREE.Vector3,
    onCollect: (coin: CoinLocation) => void
  ): void {
    const t = performance.now() * 0.0025;
    for (const c of this.coins) {
      if (c.collected) continue;

      c.group.rotation.y += dt * 2.2;
      c.ring.rotation.x += dt * 1.6;
      c.group.position.y = 1.05 + Math.sin(t + c.info.id) * 0.16;

      const dist = Math.hypot(c.info.x - playerPos.x, c.info.z - playerPos.z);
      if (dist < 1.9) {
        c.collected = true;
        c.group.visible = false;
        this.collectedCount += 1;
        this.collectedOrder.push(c.info.id);
        soundEngine.playUI(true);
        onCollect(c.info);
      }
    }
  }

  public clear(): void {
    for (const c of this.coins) {
      this.scene.remove(c.group);
    }
    this.coins = [];
  }
}
