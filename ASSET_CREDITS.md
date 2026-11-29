# ASSET CREDITS & LICENSE VERIFICATION

All external 3D models, PBR textures, and sky HDRIs integrated into **PROJECT ECHO** have been verified as **CC0 1.0 Universal (Public Domain)** or permissive open-source licenses. No copyrighted GTA assets, paid assets, or subscription-only resources are used.

---

## 1. 3D Characters, Robots, Weapons & City Architecture

- **Creator:** Quaternius (`https://quaternius.com`)
- **Source Packs:**
  - *Cyberpunk Game Kit* — https://quaternius.com/packs/cyberpunkgamekit.html
  - *Sci-Fi Modular Gun Pack* — https://quaternius.com/packs/scifimodularguns.html
  - *Ultimate Buildings Pack (Buildings Pack 2)* — https://quaternius.com/packs/ultimatetexturedbuildings.html
  - *Modular Streets Pack* — https://quaternius.com/packs/modularstreets.html
- **Mirror Used for Direct GLB Retrieval:** `trebeljahr/quaternius-showcase` (`https://github.com/trebeljahr/quaternius-showcase`, upstream licenses verified in `LICENSES.md`)
- **License:** CC0 1.0 Universal (`https://creativecommons.org/publicdomain/zero/1.0/`)
- **Attribution Requirement:** None required (credited voluntarily)
- **File Format:** `.glb`

| Local File (`frontend/public/models/`) | Asset Name | Role in Game |
| --- | --- | --- |
| `enemy_scout_flying.glb` | `Enemy_Flying_Gun.glb` | Enemy A – SCOUT (fast aerial drone robot) |
| `enemy_hunter_2legs.glb` | `Enemy_2Legs_Gun.glb` | Enemy B – HUNTER (medium bipedal combat robot) |
| `enemy_guardian_large.glb` | `Enemy_Large_Gun.glb` | Enemy C – GUARDIAN (heavy armored robot) |
| `weapon_ar1.glb` | `AR_1.glb` | Player assault rifle attached to character hand bone |
| `building_1story.glb` | `1Story_Sign_Mat.glb` | Main Street & Back Alley industrial storefront |
| `building_2story.glb` | `2Story_Mat.glb` | Two-story abandoned city building |
| `building_3story.glb` | `3Story_Slim_Mat.glb` | Three-story alley/urban structure |
| `building_4story.glb` | `4Story_Wide_2Doors_Mat.glb` | Multi-story industrial block |
| `streetlight_single.glb` | `Streetlight_Single.glb` | Main Street streetlights |
| `streetlight_double.glb` | `Streetlight_Double.glb` | Boulevard double streetlights |
| `fence.glb` | `Fence.glb` | Alleyway perimeter fencing |
| `ac_stacked.glb` | `AC_Stacked.glb` | Warehouse industrial HVAC machinery |
| `computer_large.glb` | `Computer_Large.glb` | Warehouse control terminal prop |
| `antenna.glb` | `Antenna_1.glb` | Exploration yard communications tower |

---

## 2. PBR Textures, Sky HDRI & Industrial Props

- **Source Website & API:** Poly Haven (`https://polyhaven.com`, `https://api.polyhaven.com`)
- **Creators:** Poly Haven team (Rob Tuytel, Greg Zaal, Amal Kumar, Rico Cilliers, and contributors)
- **License:** CC0 1.0 Universal (`https://polyhaven.com/license`)
- **Attribution Requirement:** None required for standalone CC0 assets (credited voluntarily)

| Local Asset (`frontend/public/`) | Asset Name | Download / Page URL | Format |
| --- | --- | --- | --- |
| `textures/asphalt_floor/` | Asphalt Floor | https://polyhaven.com/a/asphalt_floor | 1K JPG (Diffuse, Normal GL, Roughness) |
| `textures/brushed_concrete/` | Brushed Concrete | https://polyhaven.com/a/brushed_concrete | 1K JPG (Diffuse, Normal GL, Roughness) |
| `textures/rust_coarse_01/` | Rust Coarse 01 | https://polyhaven.com/a/rust_coarse_01 | 1K JPG (Diffuse, Normal GL, Roughness) |
| `textures/corrugated_iron/` | Corrugated Iron | https://polyhaven.com/a/corrugated_iron | 1K JPG (Diffuse, Normal GL, Roughness) |
| `textures/brick_wall_02/` | Brick Wall 02 | https://polyhaven.com/a/brick_wall_02 | 1K JPG (Diffuse, Normal GL, Roughness) |
| `hdri/belfast_sunset_puresky_1k.hdr` | Belfast Sunset (Pure Sky) | https://polyhaven.com/a/belfast_sunset_puresky | 1K `.hdr` |
| `models/props/Barrel_01/` | Industrial Barrel 01 | https://polyhaven.com/a/Barrel_01 | 1K `.gltf` + `.bin` + `.jpg` |
| `models/props/Barrel_02/` | Industrial Barrel 02 | https://polyhaven.com/a/Barrel_02 | 1K `.gltf` + `.bin` + `.jpg` |
| `models/props/ammo_box/` | Ammo Box | https://polyhaven.com/a/ammo_box | 1K `.gltf` + `.bin` + `.jpg` |

---

## 3. Audio & Software Libraries

- **Sound Effects & Ambience:** 100% original procedural Web Audio API synthesizer (`frontend/src/utils/audio.ts`) generating gunfire, plasma fire, reload clicks, metallic impacts, footsteps, dodge whoosh, explosions, and industrial wind drone offline with zero copyrighted audio files.
- **Open-Source Software Stack:**
  - Three.js (MIT)
  - Rapier3D `@dimforge/rapier3d-compat` (Apache-2.0)
  - Chart.js (MIT)
  - Vite & TypeScript (MIT / Apache-2.0)
  - FastAPI & Uvicorn (MIT / BSD-3-Clause)
  - PyTorch, NumPy, Pandas, Scikit-learn (BSD-3-Clause)
