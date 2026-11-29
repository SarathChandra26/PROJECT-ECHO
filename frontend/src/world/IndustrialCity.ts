import * as THREE from "three";
import { normalizeModelToHeight, type AssetManager, type PBRMaterialMaps } from "../utils/assets";
import type { ColliderBox } from "../utils/types";

export interface WorldBuildResult {
  colliders: ColliderBox[];
  coverPositions: THREE.Vector3[];
  playerSpawn: THREE.Vector3;
  enemySpawns: THREE.Vector3[];
  zoneLabels: Array<{ name: string; pos: THREE.Vector3 }>;
  dispose: () => void;
}

function makeDarkPBRMaterial(
  maps: PBRMaterialMaps | undefined,
  tintColor: number,
  roughness = 0.8,
  metalness = 0.15
): THREE.MeshStandardMaterial {
  if (maps) {
    return new THREE.MeshStandardMaterial({
      color: tintColor,
      map: maps.map,
      normalMap: maps.normalMap,
      roughnessMap: maps.roughnessMap,
      roughness,
      metalness,
    });
  }
  return new THREE.MeshStandardMaterial({ color: tintColor, roughness, metalness });
}

function createDarkNightSkyDome(): THREE.Mesh {
  const geo = new THREE.SphereGeometry(195, 24, 16);
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      topColor: { value: new THREE.Color(0x030711) },
      midColor: { value: new THREE.Color(0x0b1526) },
      horizonColor: { value: new THREE.Color(0x16243a) },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 topColor;
      uniform vec3 midColor;
      uniform vec3 horizonColor;
      varying vec3 vWorldPos;
      void main() {
        float h = normalize(vWorldPos).y;
        vec3 col = mix(horizonColor, midColor, smoothstep(0.0, 0.28, max(h, 0.0)));
        col = mix(col, topColor, smoothstep(0.28, 0.85, max(h, 0.0)));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  return new THREE.Mesh(geo, mat);
}

/**
 * Builds the 5-zone dark cyber-industrial city for PROJECT ECHO:
 * A. Main Street
 * B. Industrial Warehouse
 * C. Combat Zone
 * D. Back Alleys
 * E. Exploration Yard
 */
export function buildIndustrialCity(scene: THREE.Scene, assets: AssetManager): WorldBuildResult {
  const colliders: ColliderBox[] = [];
  const coverPositions: THREE.Vector3[] = [];
  const disposables: Array<{ dispose: () => void }> = [];

  const track = <T extends { dispose: () => void }>(item: T): T => {
    disposables.push(item);
    return item;
  };

  // Dark Gaming Theme Sky + Subtle PBR Reflections + Deep Night Fog
  const skyDome = createDarkNightSkyDome();
  track(skyDome.geometry);
  track(skyDome.material as THREE.Material);
  scene.add(skyDome);

  if (assets.assets.hdri) {
    scene.environment = assets.assets.hdri;
    scene.environmentIntensity = 0.25;
  }
  scene.background = new THREE.Color(0x050912);
  scene.fog = new THREE.FogExp2(0x070c16, 0.0125);

  // High-Contrast Moonlit Key + Cool Sky Fill
  const hemi = new THREE.HemisphereLight(0x3a5a8c, 0x10131a, 0.65);
  scene.add(hemi);

  const moon = new THREE.DirectionalLight(0x9ac6ff, 1.95);
  moon.position.set(44, 62, 36);
  moon.castShadow = true;
  moon.shadow.mapSize.set(2048, 2048);
  moon.shadow.camera.near = 6;
  moon.shadow.camera.far = 165;
  moon.shadow.camera.left = -74;
  moon.shadow.camera.right = 74;
  moon.shadow.camera.top = 74;
  moon.shadow.camera.bottom = -74;
  moon.shadow.bias = -0.0005;
  scene.add(moon);

  // Darkened High-Graphics PBR Materials
  const concreteMat = track(makeDarkPBRMaterial(assets.assets.textures.get("concrete"), 0x5c6673, 0.85, 0.12));
  const asphaltMat = track(makeDarkPBRMaterial(assets.assets.textures.get("asphalt"), 0x3b414a, 0.45, 0.18));
  const rustMat = track(makeDarkPBRMaterial(assets.assets.textures.get("rust"), 0x7c4932, 0.72, 0.58));
  const ironMat = track(makeDarkPBRMaterial(assets.assets.textures.get("corrugated"), 0x586675, 0.5, 0.78));
  const brickMat = track(makeDarkPBRMaterial(assets.assets.textures.get("brick"), 0x6b453c, 0.88, 0.08));

  const darkSteelMat = track(new THREE.MeshStandardMaterial({ color: 0x1b2129, roughness: 0.38, metalness: 0.85 }));
  const stripeYellowMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xd9a126,
      emissive: 0x3a2600,
      emissiveIntensity: 0.35,
      roughness: 0.65,
    })
  );
  const containerBlueMat = track(new THREE.MeshStandardMaterial({ color: 0x1a3e5c, roughness: 0.55, metalness: 0.55 }));
  const containerOliveMat = track(new THREE.MeshStandardMaterial({ color: 0x2f3e2b, roughness: 0.6, metalness: 0.48 }));
  const neonCyanMat = track(
    new THREE.MeshStandardMaterial({
      color: 0x00e5ff,
      emissive: 0x00e5ff,
      emissiveIntensity: 2.2,
    })
  );
  const neonAmberMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xffaa33,
      emissive: 0xff8800,
      emissiveIntensity: 2.4,
    })
  );
  const hazardMat = track(
    new THREE.MeshStandardMaterial({
      color: 0xff4b2b,
      emissive: 0xff3b1f,
      emissiveIntensity: 2.0,
      roughness: 0.35,
    })
  );

  // Base Concrete City Ground (140m x 140m)
  const groundGeo = track(new THREE.PlaneGeometry(140, 140));
  const ground = new THREE.Mesh(groundGeo, concreteMat);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const addBox = (
    id: string,
    w: number,
    h: number,
    d: number,
    x: number,
    y: number,
    z: number,
    mat: THREE.Material,
    isCover = false
  ): THREE.Mesh => {
    const geo = track(new THREE.BoxGeometry(w, h, d));
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    colliders.push({ id, x, y, z, hx: w / 2, hy: h / 2, hz: d / 2, isCover });
    if (isCover) coverPositions.push(new THREE.Vector3(x, 0, z));
    return mesh;
  };

  // Perimeter Industrial Walls + Distant Dark Skyline Silhouettes
  addBox("wall_north", 140, 5.5, 2, 0, 2.75, -69, darkSteelMat);
  addBox("wall_south", 140, 5.5, 2, 0, 2.75, 69, darkSteelMat);
  addBox("wall_west", 2, 5.5, 136, -69, 2.75, 0, darkSteelMat);
  addBox("wall_east", 2, 5.5, 136, 69, 2.75, 0, darkSteelMat);

  // Distant atmospheric skyline silhouettes outside arena walls
  const skylineGeo = track(new THREE.BoxGeometry(1, 1, 1));
  const skylineMat = track(new THREE.MeshBasicMaterial({ color: 0x09101d }));
  const skylineCount = 28;
  const skylineInst = new THREE.InstancedMesh(skylineGeo, skylineMat, skylineCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < skylineCount; i++) {
    const angle = (i / skylineCount) * Math.PI * 2;
    const dist = 94 + (i % 3) * 14;
    const h = 24 + ((i * 17) % 34);
    dummy.position.set(Math.cos(angle) * dist, h / 2, Math.sin(angle) * dist);
    dummy.scale.set(12 + (i % 4) * 4, h, 12 + ((i + 2) % 3) * 4);
    dummy.rotation.set(0, angle, 0);
    dummy.updateMatrix();
    skylineInst.setMatrixAt(i, dummy.matrix);
  }
  scene.add(skylineInst);

  // =========================================================================
  // ZONE A: MAIN STREET (z: -8 .. +8, x: -66 .. +66)
  // =========================================================================
  const roadGeo = track(new THREE.PlaneGeometry(132, 16));
  const mainRoad = new THREE.Mesh(roadGeo, asphaltMat);
  mainRoad.rotation.x = -Math.PI / 2;
  mainRoad.position.set(0, 0.02, 0);
  mainRoad.receiveShadow = true;
  scene.add(mainRoad);

  // Cross-street heading north-south at x = 22
  const crossRoadGeo = track(new THREE.PlaneGeometry(12, 128));
  const crossRoad = new THREE.Mesh(crossRoadGeo, asphaltMat);
  crossRoad.rotation.x = -Math.PI / 2;
  crossRoad.position.set(22, 0.015, 0);
  crossRoad.receiveShadow = true;
  scene.add(crossRoad);

  // Road dashed markings (InstancedMesh)
  const dashGeo = track(new THREE.BoxGeometry(3.2, 0.02, 0.26));
  const dashMesh = new THREE.InstancedMesh(dashGeo, stripeYellowMat, 22);
  dashMesh.receiveShadow = true;
  for (let i = 0; i < 22; i++) {
    dummy.position.set(-58 + i * 5.6, 0.03, 0);
    dummy.scale.set(1, 1, 1);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    dashMesh.setMatrixAt(i, dummy.matrix);
  }
  scene.add(dashMesh);

  // Properly Scaled Streetlights (5.8m tall) with glowing bulbs & warm pools
  const lightPositions: Array<[number, number, number]> = [
    [-46, 8.8, 0],
    [-20, 8.8, 0],
    [6, 8.8, 0],
    [36, 8.8, 0],
    [-34, -8.8, Math.PI],
    [-8, -8.8, Math.PI],
    [40, -8.8, Math.PI],
  ];
  for (let i = 0; i < lightPositions.length; i++) {
    const [lx, lz, rot] = lightPositions[i];
    const rawLamp = assets.cloneModel("streetlightSingle");
    if (rawLamp) {
      const { wrapper } = normalizeModelToHeight(rawLamp, 5.8);
      wrapper.position.set(lx, 0, lz);
      wrapper.rotation.y = rot;
      scene.add(wrapper);
    } else {
      addBox(`lamp_${i}`, 0.3, 5.8, 0.3, lx, 2.9, lz, darkSteelMat);
    }
    colliders.push({ id: `lamp_col_${i}`, x: lx, y: 2.9, z: lz, hx: 0.35, hy: 2.9, hz: 0.35 });

    // Glowing lantern head + warm road illumination
    const bulb = new THREE.Mesh(track(new THREE.SphereGeometry(0.18, 8, 8)), neonAmberMat);
    const offsetZ = rot === 0 ? -1.1 : 1.1;
    bulb.position.set(lx, 5.45, lz + offsetZ);
    scene.add(bulb);

    const pt = new THREE.PointLight(0xff9f45, 18, 24, 1.55);
    pt.position.set(lx, 5.1, lz + offsetZ);
    scene.add(pt);
  }

  // Abandoned Industrial Trucks along Main Street
  const buildAbandonedTruck = (id: string, x: number, z: number, rotY: number, bodyMat: THREE.Material) => {
    const grp = new THREE.Group();
    grp.position.set(x, 0, z);
    grp.rotation.y = rotY;

    const chassis = new THREE.Mesh(track(new THREE.BoxGeometry(2.5, 0.7, 5.8)), darkSteelMat);
    chassis.position.y = 0.75;
    chassis.castShadow = true;
    chassis.receiveShadow = true;
    grp.add(chassis);

    const cab = new THREE.Mesh(track(new THREE.BoxGeometry(2.35, 1.5, 2.1)), bodyMat);
    cab.position.set(0, 1.65, 1.55);
    cab.castShadow = true;
    cab.receiveShadow = true;
    grp.add(cab);

    const cargo = new THREE.Mesh(track(new THREE.BoxGeometry(2.45, 1.65, 3.3)), rustMat);
    cargo.position.set(0, 1.72, -1.2);
    cargo.castShadow = true;
    cargo.receiveShadow = true;
    grp.add(cargo);

    const wheelGeo = track(new THREE.CylinderGeometry(0.48, 0.48, 0.38, 12));
    for (const wx of [-1.25, 1.25]) {
      for (const wz of [-1.9, 1.75]) {
        const w = new THREE.Mesh(wheelGeo, darkSteelMat);
        w.rotation.z = Math.PI / 2;
        w.position.set(wx, 0.48, wz);
        w.castShadow = true;
        grp.add(w);
      }
    }
    scene.add(grp);

    const isRotated = Math.abs(Math.sin(rotY)) > 0.5;
    colliders.push({
      id,
      x,
      y: 1.3,
      z,
      hx: isRotated ? 3.0 : 1.35,
      hy: 1.3,
      hz: isRotated ? 1.35 : 3.0,
      isCover: true,
    });
    coverPositions.push(new THREE.Vector3(x, 0, z));
  };

  buildAbandonedTruck("truck_main_1", -32, 3.6, Math.PI * 0.42, containerOliveMat);
  buildAbandonedTruck("truck_main_2", 10, -4.0, -Math.PI * 0.46, containerBlueMat);
  buildAbandonedTruck("truck_exp_1", 44, 24, 0.25, rustMat);

  // Concrete Jersey Barriers with glowing hazard strip
  const barrierCoords: Array<[number, number, number]> = [
    [-42, -5.2, 0],
    [-16, 5.4, 0.15],
    [14, 5.0, -0.2],
    [32, -5.4, 0.1],
    [22, -26, Math.PI / 2],
    [-4, -22, 0],
  ];
  const barrierGeo = track(new THREE.BoxGeometry(3.2, 1.05, 0.75));
  const barrierInst = new THREE.InstancedMesh(barrierGeo, concreteMat, barrierCoords.length);
  barrierInst.castShadow = true;
  barrierInst.receiveShadow = true;
  barrierCoords.forEach(([bx, bz, rot], idx) => {
    dummy.position.set(bx, 0.525, bz);
    dummy.scale.set(1, 1, 1);
    dummy.rotation.set(0, rot, 0);
    dummy.updateMatrix();
    barrierInst.setMatrixAt(idx, dummy.matrix);
    const rotated = Math.abs(Math.sin(rot)) > 0.5;
    colliders.push({
      id: `barrier_${idx}`,
      x: bx,
      y: 0.525,
      z: bz,
      hx: rotated ? 0.42 : 1.6,
      hy: 0.525,
      hz: rotated ? 1.6 : 0.42,
      isCover: true,
    });
    coverPositions.push(new THREE.Vector3(bx, 0, bz));
  });
  scene.add(barrierInst);

  // =========================================================================
  // REAL QUATERNIUS CC0 BUILDINGS (Exact Normalized Heights, Clear of Roads!)
  // =========================================================================
  const placeBuilding = (
    id: string,
    modelKey: string,
    targetHeight: number,
    x: number,
    z: number,
    rotY: number
  ) => {
    const mdl = assets.cloneModel(modelKey);
    if (mdl) {
      const { size, wrapper } = normalizeModelToHeight(mdl, targetHeight, true);
      wrapper.position.set(x, 0, z);
      wrapper.rotation.y = rotY;
      scene.add(wrapper);

      // Darken overly bright building materials slightly to fit night aesthetic
      wrapper.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mat = (obj as THREE.Mesh).material as THREE.MeshStandardMaterial;
          if (mat && mat.color) {
            mat.color.multiplyScalar(0.62);
          }
        }
      });

      const rotated = Math.abs(Math.sin(rotY)) > 0.5;
      const hx = (rotated ? size.z : size.x) * 0.48;
      const hz = (rotated ? size.x : size.z) * 0.48;
      colliders.push({
        id,
        x,
        y: size.y * 0.5,
        z,
        hx: Math.max(2.0, hx),
        hy: Math.max(2.0, size.y * 0.5),
        hz: Math.max(2.0, hz),
      });
    } else {
      addBox(id, 10, targetHeight, 10, x, targetHeight / 2, z, brickMat);
    }
  };

  // Back Alleys buildings (Zone D: z >= +24, well south of Main Street road!)
  placeBuilding("bldg_alley_1", "building3", 11.5, -48, 28, 0);
  placeBuilding("bldg_alley_2", "building2", 8.5, -24, 28, Math.PI / 2);
  placeBuilding("bldg_alley_3", "building4", 14.0, -46, 52, Math.PI);
  placeBuilding("bldg_alley_4", "building2", 8.5, -18, 50, -Math.PI / 2);
  placeBuilding("bldg_alley_5", "building3", 11.5, 4, 29, 0);
  placeBuilding("bldg_alley_6", "building1", 5.8, 5, 50, Math.PI);

  // East flank buildings bordering Exploration / Combat Zone
  placeBuilding("bldg_north_1", "building2", 8.5, 52, -38, -Math.PI / 2);
  placeBuilding("bldg_north_2", "building1", 5.8, 52, -18, -Math.PI / 2);

  // =========================================================================
  // ZONE B: INDUSTRIAL WAREHOUSE (x: -58 .. -22, z: -56 .. -20)
  // =========================================================================
  const whFloor = new THREE.Mesh(track(new THREE.BoxGeometry(36, 0.2, 36)), concreteMat);
  whFloor.position.set(-40, 0.05, -38);
  whFloor.receiveShadow = true;
  scene.add(whFloor);

  addBox("wh_wall_west", 1.2, 8.5, 36, -57.5, 4.25, -38, ironMat);
  addBox("wh_wall_north", 36, 8.5, 1.2, -40, 4.25, -55.5, ironMat);
  addBox("wh_wall_east_n", 1.2, 8.5, 11, -22.5, 4.25, -50, ironMat);
  addBox("wh_wall_east_s", 1.2, 8.5, 11, -22.5, 4.25, -26, ironMat);
  addBox("wh_wall_south_w", 11, 8.5, 1.2, -52, 4.25, -20.5, ironMat);
  addBox("wh_wall_south_e", 11, 8.5, 1.2, -28, 4.25, -20.5, ironMat);

  for (let bz = -52; bz <= -24; bz += 7) {
    addBox(`wh_beam_${bz}`, 36, 0.5, 0.5, -40, 8.5, bz, darkSteelMat);
  }
  const whLight = new THREE.PointLight(0x38bdf8, 22, 36, 1.4);
  whLight.position.set(-40, 7.2, -38);
  scene.add(whLight);

  addBox("wh_container_1", 6.2, 2.8, 2.6, -48, 1.4, -44, containerBlueMat, true);
  addBox("wh_container_2", 2.6, 2.8, 6.2, -33, 1.4, -34, rustMat, true);
  addBox("wh_crate_1", 2.2, 1.6, 2.2, -45, 0.8, -30, containerOliveMat, true);

  const placeNormalizedProp = (
    modelKey: string,
    targetHeight: number,
    x: number,
    z: number,
    rotY = 0,
    addCol = false
  ) => {
    const raw = assets.cloneModel(modelKey);
    if (raw) {
      const { wrapper } = normalizeModelToHeight(raw, targetHeight, true);
      wrapper.position.set(x, 0, z);
      wrapper.rotation.y = rotY;
      scene.add(wrapper);
    }
    if (addCol) {
      colliders.push({
        id: `prop_${modelKey}_${x}_${z}`,
        x,
        y: targetHeight * 0.5,
        z,
        hx: 0.65,
        hy: targetHeight * 0.5,
        hz: 0.65,
        isCover: true,
      });
      coverPositions.push(new THREE.Vector3(x, 0, z));
    }
  };

  placeNormalizedProp("barrel1", 1.05, -43, -43, 0.3, true);
  placeNormalizedProp("barrel2", 1.05, -41.7, -42, 1.1, true);
  placeNormalizedProp("ammoBox", 0.55, -35, -45, 0.6, false);
  placeNormalizedProp("computerLarge", 1.85, -53, -49, Math.PI / 2, true);
  placeNormalizedProp("acStacked", 2.2, -54, -27, Math.PI / 2, true);

  // =========================================================================
  // ZONE C: COMBAT ZONE ARENA (x: -16 .. +28, z: -56 .. -16)
  // =========================================================================
  addBox("cz_container_1", 6.4, 2.8, 2.6, -6, 1.4, -36, containerBlueMat, true);
  addBox("cz_container_2", 2.6, 2.8, 6.4, 10, 1.4, -42, containerOliveMat, true);
  addBox("cz_cover_1", 4.2, 1.35, 0.9, 2, 0.675, -28, concreteMat, true);
  addBox("cz_cover_2", 0.9, 1.35, 4.2, -11, 0.675, -24, concreteMat, true);
  addBox("cz_cover_3", 4.2, 1.35, 0.9, 14, 0.675, -24, concreteMat, true);
  addBox("cz_cover_4", 2.2, 1.5, 2.2, 3, 0.75, -48, rustMat, true);

  // Glowing neon cyan trim strips on tactical cover walls
  const strip1 = new THREE.Mesh(track(new THREE.BoxGeometry(4.0, 0.08, 0.94)), neonCyanMat);
  strip1.position.set(2, 1.25, -28);
  const strip2 = new THREE.Mesh(track(new THREE.BoxGeometry(4.0, 0.08, 0.94)), neonCyanMat);
  strip2.position.set(14, 1.25, -24);
  scene.add(strip1, strip2);

  // Glowing tactical hazard beacons + point lights marking Combat Zone
  for (const [hx, hz] of [[-14, -18], [16, -18], [-14, -50], [16, -50]]) {
    const pylon = new THREE.Mesh(track(new THREE.CylinderGeometry(0.16, 0.26, 1.35, 8)), hazardMat);
    pylon.position.set(hx, 0.675, hz);
    scene.add(pylon);
    const pLight = new THREE.PointLight(0xff4526, 10, 14, 1.6);
    pLight.position.set(hx, 1.6, hz);
    scene.add(pLight);
  }

  // =========================================================================
  // ZONE E: EXPLORATION AREA / POWER SUBSTATION (x: +30 .. +62, z: +14 .. +58)
  // =========================================================================
  addBox("exp_silo_pad", 14, 0.4, 14, 46, 0.2, 38, concreteMat);
  const siloGeo = track(new THREE.CylinderGeometry(3.2, 3.2, 7.5, 16));
  const silo1 = new THREE.Mesh(siloGeo, ironMat);
  silo1.position.set(43, 3.9, 36);
  silo1.castShadow = true;
  silo1.receiveShadow = true;
  scene.add(silo1);
  colliders.push({ id: "exp_silo_1", x: 43, y: 3.75, z: 36, hx: 3.2, hy: 3.75, hz: 3.2, isCover: true });
  coverPositions.push(new THREE.Vector3(43, 0, 36));

  const silo2 = new THREE.Mesh(siloGeo, rustMat);
  silo2.position.set(50, 3.9, 41);
  silo2.castShadow = true;
  silo2.receiveShadow = true;
  scene.add(silo2);
  colliders.push({ id: "exp_silo_2", x: 50, y: 3.75, z: 41, hx: 3.2, hy: 3.75, hz: 3.2, isCover: true });
  coverPositions.push(new THREE.Vector3(50, 0, 41));

  placeNormalizedProp("antenna", 10.5, 56, 22, 0, true);
  placeNormalizedProp("barrel1", 1.05, 36, 48, 0.2, true);
  placeNormalizedProp("barrel2", 1.05, 37.4, 49, 1.8, true);
  addBox("exp_cover_1", 5.5, 2.6, 2.5, 34, 1.3, 28, containerBlueMat, true);

  // Alleyway chain-link fences (normalized height 2.1m) & dumpsters
  for (let fx = -38; fx <= -12; fx += 4) {
    placeNormalizedProp("fence", 2.1, fx, 16, 0, false);
  }
  addBox("alley_fence_col", 28, 2.1, 0.5, -25, 1.05, 16, darkSteelMat, true);
  addBox("alley_dumpster_1", 2.8, 1.4, 1.7, -34, 0.7, 38, containerOliveMat, true);
  addBox("alley_dumpster_2", 1.7, 1.4, 2.8, -8, 0.7, 36, rustMat, true);

  return {
    colliders,
    coverPositions,
    playerSpawn: new THREE.Vector3(-4, 0, 2),
    enemySpawns: [
      new THREE.Vector3(6, 0, -34),    // Combat Zone
      new THREE.Vector3(-38, 0, -36),  // Industrial Warehouse
      new THREE.Vector3(38, 0, -14),   // East Street / Exploration edge
      new THREE.Vector3(-32, 0, 38),   // Back Alleys
      new THREE.Vector3(44, 0, 20),    // Exploration Substation
      new THREE.Vector3(-12, 0, -48),  // North Combat Zone
    ],
    zoneLabels: [
      { name: "MAIN STREET", pos: new THREE.Vector3(0, 0, 0) },
      { name: "INDUSTRIAL WAREHOUSE", pos: new THREE.Vector3(-40, 0, -38) },
      { name: "COMBAT ZONE", pos: new THREE.Vector3(2, 0, -34) },
      { name: "BACK ALLEYS", pos: new THREE.Vector3(-24, 0, 38) },
      { name: "EXPLORATION YARD", pos: new THREE.Vector3(46, 0, 32) },
    ],
    dispose: () => {
      disposables.forEach((d) => d.dispose());
    },
  };
}
