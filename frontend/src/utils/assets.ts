import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RGBELoader } from "three/examples/jsm/loaders/RGBELoader.js";
import * as SkeletonUtils from "three/examples/jsm/utils/SkeletonUtils.js";

export interface PBRMaterialMaps {
  map: THREE.Texture;
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
}

export interface LoadedAssets {
  models: Map<string, GLTF>;
  textures: Map<string, PBRMaterialMaps>;
  hdri: THREE.DataTexture | null;
}

const MODEL_PATHS: Record<string, string> = {
  scout: "/models/enemy_scout_flying.glb",
  hunter: "/models/enemy_hunter_2legs.glb",
  guardian: "/models/enemy_guardian_large.glb",
  weapon: "/models/weapon_ar1.glb",
  building1: "/models/building_1story.glb",
  building2: "/models/building_2story.glb",
  building3: "/models/building_3story.glb",
  building4: "/models/building_4story.glb",
  streetlightDouble: "/models/streetlight_double.glb",
  streetlightSingle: "/models/streetlight_single.glb",
  fence: "/models/fence.glb",
  acStacked: "/models/ac_stacked.glb",
  computerLarge: "/models/computer_large.glb",
  antenna: "/models/antenna.glb",
  barrel1: "/models/props/Barrel_01/Barrel_01_1k.gltf",
  barrel2: "/models/props/Barrel_02/Barrel_02_1k.gltf",
  ammoBox: "/models/props/ammo_box/ammo_box_1k.gltf",
};

const TEXTURE_SETS: Record<string, { folder: string; repeat: [number, number] }> = {
  asphalt: { folder: "asphalt_floor", repeat: [22, 6] },
  concrete: { folder: "brushed_concrete", repeat: [18, 18] },
  rust: { folder: "rust_coarse_01", repeat: [2, 2] },
  corrugated: { folder: "corrugated_iron", repeat: [5, 2] },
  brick: { folder: "brick_wall_02", repeat: [3, 2] },
};

/**
 * Uniformly scales an imported GLTF/GLB hierarchy to an exact target height
 * and centers it on X/Z with its base resting cleanly at y = 0.
 */
export function normalizeModelToHeight(
  root: THREE.Object3D,
  targetHeight: number,
  centerXZ = true
): { size: THREE.Vector3; wrapper: THREE.Group } {
  root.updateMatrixWorld(true);
  const rawBox = new THREE.Box3().setFromObject(root);
  const rawSize = new THREE.Vector3();
  rawBox.getSize(rawSize);

  const scale = rawSize.y > 1e-4 ? targetHeight / rawSize.y : 1.0;
  root.scale.multiplyScalar(scale);
  root.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(root);
  const center = new THREE.Vector3();
  const finalSize = new THREE.Vector3();
  scaledBox.getCenter(center);
  scaledBox.getSize(finalSize);

  const wrapper = new THREE.Group();
  root.position.set(
    centerXZ ? root.position.x - center.x : root.position.x,
    root.position.y - scaledBox.min.y,
    centerXZ ? root.position.z - center.z : root.position.z
  );
  wrapper.add(root);
  wrapper.updateMatrixWorld(true);
  return { size: finalSize, wrapper };
}

export class AssetManager {
  private gltfLoader = new GLTFLoader();
  private texLoader = new THREE.TextureLoader();
  private rgbeLoader = new RGBELoader();

  public assets: LoadedAssets = {
    models: new Map(),
    textures: new Map(),
    hdri: null,
  };

  public async loadAll(
    maxAnisotropy: number,
    onProgress?: (progress: number, label: string) => void
  ): Promise<LoadedAssets> {
    const modelEntries = Object.entries(MODEL_PATHS);
    const texEntries = Object.entries(TEXTURE_SETS);
    const total = modelEntries.length + texEntries.length + 1;
    let done = 0;

    const bump = (label: string) => {
      done += 1;
      onProgress?.(Math.min(1, done / total), label);
    };

    try {
      const hdr = await this.rgbeLoader.loadAsync("/hdri/belfast_sunset_puresky_1k.hdr");
      hdr.mapping = THREE.EquirectangularReflectionMapping;
      this.assets.hdri = hdr;
    } catch (err) {
      console.warn("HDRI load fallback:", err);
    }
    bump("Environment Reflection Map");

    await Promise.all(
      texEntries.map(async ([key, cfg]) => {
        try {
          const [map, normalMap, roughnessMap] = await Promise.all([
            this.texLoader.loadAsync(`/textures/${cfg.folder}/diffuse.jpg`),
            this.texLoader.loadAsync(`/textures/${cfg.folder}/normal.jpg`),
            this.texLoader.loadAsync(`/textures/${cfg.folder}/roughness.jpg`),
          ]);
          map.colorSpace = THREE.SRGBColorSpace;
          for (const t of [map, normalMap, roughnessMap]) {
            t.wrapS = THREE.RepeatWrapping;
            t.wrapT = THREE.RepeatWrapping;
            t.repeat.set(cfg.repeat[0], cfg.repeat[1]);
            t.anisotropy = Math.min(8, maxAnisotropy);
          }
          this.assets.textures.set(key, { map, normalMap, roughnessMap });
        } catch (err) {
          console.warn(`Texture ${key} fallback:`, err);
        }
        bump(`PBR Texture: ${key}`);
      })
    );

    await Promise.all(
      modelEntries.map(async ([key, url]) => {
        try {
          const gltf = await this.gltfLoader.loadAsync(url);
          // Strip any embedded Blender Sun/Camera nodes so they do not pollute scene lighting
          const toRemove: THREE.Object3D[] = [];
          gltf.scene.traverse((obj) => {
            if ((obj as THREE.Light).isLight || (obj as THREE.Camera).isCamera) {
              toRemove.push(obj);
            } else if ((obj as THREE.Mesh).isMesh) {
              const mesh = obj as THREE.Mesh;
              mesh.castShadow = true;
              mesh.receiveShadow = true;
            }
          });
          for (const rem of toRemove) {
            rem.parent?.remove(rem);
          }
          this.assets.models.set(key, gltf);
        } catch (err) {
          console.warn(`Model ${key} fallback:`, err);
        }
        bump(`3D Model: ${key}`);
      })
    );

    return this.assets;
  }

  public cloneModel(key: string): THREE.Object3D | null {
    const gltf = this.assets.models.get(key);
    if (!gltf) return null;
    return SkeletonUtils.clone(gltf.scene);
  }

  public getAnimations(key: string): THREE.AnimationClip[] {
    return this.assets.models.get(key)?.animations ?? [];
  }
}
