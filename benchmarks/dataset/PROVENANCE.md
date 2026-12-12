# Benchmark Dataset Provenance (`concept2mesh` JCGT v3.0)

This document records the origin, generation parameters, post-processing, cryptographic hashes (SHA-256), and licensing of every input asset listed in [`paper/data/dataset_manifest.json`](../../paper/data/dataset_manifest.json).

---

## 1. Summary of Asset Categories

| Group | Count | Origin | Licence & Terms |
| :--- | :---: | :--- | :--- |
| Earlier Nano Banana scenes (`meadow`, `storm`) | 2 | Generated with Google **Nano Banana** (same image generator as the 8 v3.0 scenes); prompts and generation dates not retained | **CC BY 4.0** (subject to Google Generative AI / Gemini Terms of Service governing Nano Banana outputs) |
| Earlier Nano Banana prop (`tree`) | 1 | Generated with Google **Nano Banana** (same image generator as the 4 v3.0 props); prompt and generation date not retained | **CC BY 4.0** (subject to Google Generative AI / Gemini Terms of Service governing Nano Banana outputs) |
| Procedurally generated prop (`crystal`) | 1 | Deterministic Python/OpenCV script in `benchmarks/run_benchmarks.py` (`_generate_stylized_crystal_prop`) | **MIT** (same as `concept2mesh` source code) |
| v3.0 Nano Banana scenes (`cave_arch` .. `volcano_citadel`) | 8 | Generated specifically for the v3.0 benchmark via Google Antigravity `image-generator` (**Nano Banana**) | **CC BY 4.0** for images and prompts (subject to Google Generative AI / Gemini Terms of Service governing Nano Banana outputs) |
| v3.0 Nano Banana props (`lantern`, `shield`, `potion`, `chest`) | 4 | Generated specifically for the v3.0 benchmark via Google Antigravity `image-generator` (**Nano Banana**) | **CC BY 4.0** for images and prompts (subject to Google Generative AI / Gemini Terms of Service governing Nano Banana outputs) |
| Ground-truth 3D reference meshes (`boulder` .. `column`) | 5 | Deterministic procedural Blender script in `benchmarks/blender_render_eval.py` (`gt_prop_create`, `seed=42`) | **MIT** (same as `concept2mesh` source code) |

---

## 2. Generation Metadata (AI-Generated Assets)

- **Generator:** Google **Nano Banana** image generation model. For the 12 v3.0 assets (`cave_arch`–`volcano_citadel`, `lantern`–`chest`), invoked through the Antigravity CLI `image-generator` subagent (`generate_image` tool). The 3 earlier root assets (`target_R0_meadow.png`, `target_R3_storm.png`, `tree.jpeg`) were produced with the same image generator prior to this session.
- **Model identifier disclosure:** Product identifier only; no checkpoint ID or seed exposed by the tool API. Exact input bytes are pinned by SHA-256 below and included in the dataset directory.
- **Generation timestamps (local system clock, matching `benchmark_results.json`):**
  - 12 v3.0 assets (`cave_arch`–`volcano_citadel`, `lantern`–`chest`): `2026-12-12T12:44:41Z` – `2026-12-12T12:45:27Z` (`2026-12-12 14:44–14:45 +02:00`).
  - 3 earlier root assets (`target_R0_meadow.png`, `target_R3_storm.png`, `tree.jpeg`): generation date not retained.
- **Post-processing (12 v3.0 assets):** Native `.jpg` tool outputs were converted to lossless `.png` and resized with Pillow (`PIL.Image.Resampling.LANCZOS`) to uniform benchmark dimensions (`1024×576` RGB for all 8 v3.0 scenes; `768×768` RGB for all 4 v3.0 props). The 3 earlier root assets are used at their original workspace resolutions (`1024×572` for `meadow` and `storm`; `1752×2336` for `tree.jpeg`). No manual retouching or compositing was applied.
- **No cherry-picking (12 v3.0 assets):** Every v3.0 prompt was executed once (single pass, 1-of-1 acceptance); no outputs were regenerated or discarded after inspecting `concept2mesh` benchmark metrics.

---

## 3. Scene Inputs (`N = 10`)

### 3.1 Earlier Nano Banana Scenes (Repository Root)

Generated with Google **Nano Banana** prior to the v3.0 expansion; prompts and generation dates not retained. Used at original `1024×572` RGB PNG resolution.

| ID | File | Resolution | Category | SHA-256 | Prompt / Date |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `meadow` | `target_R0_meadow.png` | `1024×572` | `meadow_exterior` | `8a224b5f5f68c050a5c0ece47d3178f3d98957183133b78057c69ebcc8a70bbf` | Prompt not retained; generation date not retained. |
| `storm` | `target_R3_storm.png` | `1024×572` | `storm_cliff` | `24bca99c36a4170c7b7cdaf5712edba427b82273ab836da2cc28909485ac170b` | Prompt not retained; generation date not retained. |

### 3.2 v3.0 Nano Banana Scenes (`benchmarks/dataset/scenes/*.png`)

All 8 generated with Google **Nano Banana** (`AspectRatio="16:9"`, `2026-12-12T12:44:43Z–12:45:27Z`) and resized via Lanczos to `1024×576` RGB PNG.

| ID | File | Category | SHA-256 |
| :--- | :--- | :--- | :--- |
| `cave_arch` | `benchmarks/dataset/scenes/cave_arch.png` | `interior_overhang` | `88298d02e086b7737ac438643549b8e478f58c055a4b3d7174fc75a3be3923f6` |
| `cyber_alley` | `benchmarks/dataset/scenes/cyber_alley.png` | `urban_architecture` | `117791a2074a8dba42ad5c8f5520a081cafcbfd9ee302e241efdc9060a769adc` |
| `desert_ruins` | `benchmarks/dataset/scenes/desert_ruins.png` | `arid_exterior` | `420f3f4188dec2c15f465524e08313ca46d776a7efd74db2ee5ce4c5356aa696` |
| `snow_bridge` | `benchmarks/dataset/scenes/snow_bridge.png` | `alpine_exterior` | `b28e924bf472121165d115bc108bb2df0ed6e2abc2a33a8906ff07b63d0e3a63` |
| `castle_hall` | `benchmarks/dataset/scenes/castle_hall.png` | `interior_architecture` | `387e471e6b31880236299e8af41180943d52e1203ea1d62c4f63af11a3e88bb6` |
| `coral_reef` | `benchmarks/dataset/scenes/coral_reef.png` | `underwater_organic` | `08c77276211bb0ca722ba50467cafe051f0bb15edc6779076fb5913893d68011` |
| `autumn_forest` | `benchmarks/dataset/scenes/autumn_forest.png` | `foliage_exterior` | `017ab07a078720c3a7cc4e538a8733a3855e965ba438aab7065688944f20f0dd` |
| `volcano_citadel` | `benchmarks/dataset/scenes/volcano_citadel.png` | `high_contrast_exterior` | `a6b19d24e6b86fa507fc40bcef3d95329c1af3244aafd22aae092cf888daa50a` |

#### Exact Verbatim Scene Prompts

- **`cave_arch`**:
  > Stylized 2.5D indie-game concept art painting of a bioluminescent underground cavern, flat painterly shading, crisp hand-painted brushwork, clear multi-plane parallax depth separation. Dark rocky foreground stone archway and jagged cavern silhouettes framing the left, right, and top edges. In the midground, an illuminated ancient stone bridge crossing a deep chasm, brightly lit by glowing cyan and turquoise bioluminescent crystal clusters. In the distant background, vast misty stalactite and stalagmite caverns receding into soft blue-violet atmospheric fog. No text, no letters, no watermarks, no UI.

- **`cyber_alley`**:
  > Stylized 2.5D indie-game concept art painting of a rainy cyberpunk alley, flat painterly shading, crisp hand-painted brushwork, clear multi-plane parallax depth separation. Dark silhouette foreground metal pipes, conduits, and overhanging fire escapes framing the left and right edges. In the midground, a rain-slicked wet stone and metal walkway reflecting glowing cyan and magenta light, with a lone dark silhouette traveler in a hooded coat standing along the path. In the distant background, towering brutalist megastructures and aerial bridges fading into deep cyan-violet mist and rain haze. Purely abstract glowing light panels with zero readable text, no letters, no characters, no watermarks, no UI.

- **`desert_ruins`**:
  > Stylized 2.5D indie-game concept art painting of a sunlit desert canyon, flat painterly shading, crisp hand-painted brushwork, clear multi-plane parallax depth separation. Dark shadowed weathered sandstone pillars and jagged canyon rock framing the left and right edges. In the midground, brightly sunlit warm ochre and terracotta ruined temple steps and weathered stone terraces bathed in crisp desert sunlight. In the distant background, layered red desert mesas and sandstone cliffs receding into warm golden dust haze. No text, no carved letters, no watermarks, no UI.

- **`snow_bridge`**:
  > Stylized 2.5D indie-game concept art painting of a Nordic alpine gorge, flat painterly shading, crisp hand-painted brushwork, clear multi-plane parallax depth separation. Dark shadowed snow-dusted pine branches and rocky ledges framing the left, right, and top corners in the foreground. In the midground, a sunlit wooden suspension bridge with taut ropes spanning between rugged rocky cliffs above a misty gorge. In the distant background, jagged sunlit snow-covered glacier mountain peaks receding into pale mist under a crisp pale blue sky. No text, no watermarks, no UI.

- **`castle_hall`**:
  > Stylized 2.5D indie-game concept art painting in widescreen 16:9 composition, flat painterly shading with crisp hand-painted brushwork, strong multi-plane depth separation, no text, no watermarks, no UI. A gothic castle interior hall: in the immediate foreground, dark shadowed stone archway columns and Gothic rib vaults frame the left and right edges in deep indigo-charcoal silhouette. In the sunlit midground, a grand wide stone staircase rises toward a landing flanked by weathered royal crimson and gold hanging banners, illuminated by diagonal shafts of warm golden sunlight. In the distant misty background, tall arched glowing stained-glass windows recede down the vaulted hall bathed in soft atmospheric haze and cool slate-blue light.

- **`coral_reef`**:
  > Stylized 2.5D indie-game concept art painting in widescreen 16:9 composition, flat painterly shading with crisp hand-painted brushwork, strong multi-plane depth separation, no text, no watermarks, no UI. An underwater coral trench: in the immediate foreground, dark silhouettes of swaying kelp fronds and jagged branching coral reefs frame the left, right, and bottom corners in deep navy-teal shadow. In the sunlit midground, the tilted wooden hull of a sunken ship rests on a bright turquoise-lit sandy ledge surrounded by glowing colorful corals and small fish silhouettes. In the distant background, layered deep-blue reef ridges and canyon walls fade into murky cerulean haze pierced by crisp diagonal underwater sunbeams from above.

- **`autumn_forest`**:
  > Stylized 2.5D indie-game concept art painting in widescreen 16:9 composition, flat painterly shading with crisp hand-painted brushwork, strong multi-plane depth separation, no text, no watermarks, no UI. An autumn forest path: in the immediate foreground, dark silhouetted gnarled tree trunks, twisted roots, and overhanging branches frame the bottom and left edges in deep umber shadow. In the bright sunlit midground, a winding dirt path opens into a warm golden-ochre and crimson-leaved forest clearing featuring an ancient moss-covered stone lantern shrine bathed in warm sunlight. In the distant background, layered pine-covered mountain ridges recede into soft cool lavender-blue morning mist.

- **`volcano_citadel`**:
  > Stylized 2.5D indie-game concept art painting in widescreen 16:9 composition, flat painterly shading with crisp hand-painted brushwork, strong multi-plane depth separation, no text, no watermarks, no UI. A dramatic volcanic gorge: in the immediate foreground, dark jagged obsidian rock spikes and craggy cliff edges frame the left and right sides in near-black silhouette. In the midground, stepped basalt ledges and rocky bridges glow with fierce warm amber and orange light reflected from rivers of molten magma below. In the distant background, a forbidding dark spire fortress perches atop a smoking volcanic caldera peak silhouetted against glowing sulfurous haze and ash-filled atmospheric sky.

---

## 4. Isolated Prop Inputs (`N = 6`)

### 4.1 Earlier Nano Banana Prop and Procedural Prop

| ID | File | Resolution | Category | SHA-256 | Origin & Notes |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `tree` | `tree.jpeg` | `1752×2336` | `lacy_foliage_boundary` | `44918a8790779c417635e4da855a0596847842356438f1c766b70b9db2f7bdc9` | Generated with Google **Nano Banana** prior to v3.0 (lacy foliage boundary case); prompt not retained; generation date not retained. |
| `crystal` | `benchmarks/assets/stylized_crystal_prop.png` | `512×512` | `procedural_stylized` | `0fe04ee3732ac89e46147e5e0d816e8cbe4bbfab5fd7fcdc5fc03deea1414875` | Deterministically generated RGBA faceted crystal cluster via `benchmarks/run_benchmarks.py` (**MIT**). |

### 4.2 v3.0 Nano Banana Props (`benchmarks/dataset/props/*.png`)

All 4 generated with Google **Nano Banana** (`AspectRatio="1:1"`, pure `#FFFFFF` background, `2026-12-12T12:44:41Z–12:45:17Z`) and resized via Lanczos to `768×768` RGB PNG.

| ID | File | Category | SHA-256 |
| :--- | :--- | :--- | :--- |
| `lantern` | `benchmarks/dataset/props/lantern.png` | `architectural_prop` | `bfae0a5426f59b9804cce7ae654205eb0c78ac3142534f2f31d8a3d72c6613e8` |
| `shield` | `benchmarks/dataset/props/shield.png` | `equipment_prop` | `0bcd55681c17f08df360ea1dccae5113b9ab660f6806a245b0dae95449a72c0d` |
| `potion` | `benchmarks/dataset/props/potion.png` | `consumable_prop` | `183a10f3787b1140d2ba4b8dbdd29dd06b01ec6c1b6c4cded2126b7c14414321` |
| `chest` | `benchmarks/dataset/props/chest.png` | `container_prop` | `bb5040bffabb837db15ecaaf4cc39a19cff1ec95f2757022434aa69f42b8be05` |

#### Exact Verbatim Prop Prompts

- **`lantern`**:
  > A single isolated 2D stylized game prop illustration of a medieval wrought-iron hanging street lantern. The lantern features dark hammered iron metalwork with riveted straps, a small hanging ring at the top, a peaked iron cap, and warm glowing amber glass panes lit from within by a soft golden flame glow. Straight front-facing view, single object centered in a 1:1 square composition with generous margin around all edges. Hand-painted stylized indie-game 2D art style with clean painterly shading, crisp dark outlines, and rich surface texture. Completely clean solid pure white #FFFFFF background, zero ground shadow, zero drop shadow, no frame, no border, no text, no watermark, clear crisp outer silhouette.

- **`shield`**:
  > A single isolated 2D stylized game prop illustration of an ornate Viking round wooden-and-iron shield. The shield is crafted from weathered oak planks bound by a thick riveted dark iron rim, featuring intricate painted teal Norse knotwork patterns across the wooden face and a prominent polished steel boss in the center. Straight front-facing flat view, single object centered in a 1:1 square composition with generous margin around all edges. Hand-painted stylized indie-game 2D art style with clean painterly shading, crisp outlines, and rich wood and metal textures. Completely clean solid pure white #FFFFFF background, zero ground shadow, zero drop shadow, no frame, no border, no text, no watermark, clear crisp outer silhouette.

- **`potion`**:
  > A single isolated 2D stylized game prop illustration of an RPG glass alchemy potion bottle. The bulbous curved glass flask is filled two-thirds with glowing emerald green liquid with subtle rising bubbles, sealed with a textured brown cork stopper and an ornate hammered brass neck ring collar, showing crisp specular glass highlights. Straight front-facing view, single object centered in a 1:1 square composition with generous margin around all edges. Hand-painted stylized indie-game 2D art style with clean painterly shading, crisp outlines, and vibrant translucent glass effects. Completely clean solid pure white #FFFFFF background, zero ground shadow, zero drop shadow, no frame, no border, no text, no watermark, clear crisp outer silhouette.

- **`chest`**:
  > A single isolated 2D stylized game prop illustration of a closed wooden RPG treasure chest. The sturdy arched-lid chest is built from warm rich oak wood planks reinforced with heavy dark riveted iron bands and corners, featuring an ornate brass lockplate and keyhole on the front. Straight front-facing view, single object centered in a 1:1 square composition with generous margin around all edges. Hand-painted stylized indie-game 2D art style with clean painterly shading, crisp outlines, and rich wood and metal texture. Completely clean solid pure white #FFFFFF background, zero ground shadow, zero drop shadow, no frame, no border, no text, no watermark, clear crisp outer silhouette.

---

## 5. Ground-Truth 3D Reference Meshes (`N = 5`)

All 5 reference meshes (`boulder`, `suzanne`, `torus_arch`, `lantern_mesh`, `column`) used in the relief-envelope evaluation are generated deterministically at runtime inside Blender via `benchmarks/blender_render_eval.py` (`gt_prop_create`, `seed=42`) under the **MIT** licence.

---

## 6. Licensing & Terms Summary

- **Dataset images and prompts:** Released under **CC BY 4.0** (matching `paper/data/dataset_manifest.json`), subject to Google's Generative AI / Gemini Terms of Service governing the Google Nano Banana outputs.
- **Source code and procedural assets (`benchmarks/assets/stylized_crystal_prop.png` and the 5 Blender ground-truth meshes):** Released under the **MIT** licence.


---

## 7. Public-Domain Human-Painted Validation Set (`N = 3`, Separate from `N = 10` Aggregates)

To test painterly oil brushwork and varied aspect ratios outside the generated benchmark, three 19th-century public-domain landscape paintings were retrieved from Wikimedia Commons via `benchmarks/fetch_public_domain.py`, preserving each painting's original aspect ratio and scaling the longest edge to `1024 px` via Pillow Lanczos (`Image.Resampling.LANCZOS`). They are evaluated separately in `paper/data/public_domain_eval.json` and excluded from all `N = 10` aggregates.

| ID | Artwork & Artist | Year | Museum / Collection | Size (AR) | Licence | Wikimedia Commons File Page | SHA-256 |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| `sierra_nevada` | *Among the Sierra Nevada, California* — Albert Bierstadt | 1868 | Smithsonian American Art Museum | `1024×614` (`1.668`) | Public Domain (`PD-US-expired` / `PD-Art-100`) | `https://commons.wikimedia.org/wiki/File:Bierstadt_-_Among_the_Sierra_Nevada_Mountains_-_1868.jpg` | `98fe0a357af4b5f4a74b654103379e335c1db0c9ead525bacdae4fbd4be7a430` |
| `the_oxbow` | *View from Mount Holyoke, Northampton, Massachusetts, after a Thunderstorm (The Oxbow)* — Thomas Cole | 1836 | Metropolitan Museum of Art | `1024×696` (`1.471`) | Public Domain (`CC0` / `PD-US-expired` / `PD-Art-100`) | `https://commons.wikimedia.org/wiki/File:Cole_Thomas_The_Oxbow_(The_Connecticut_River_near_Northampton_1836).jpg` | `aac95c9eba5ce8ed72389a934248e541d3c7c76cdd02e614b0b6a403ebd7882d` |
| `wanderer_fog` | *Wanderer above the Sea of Fog* (*Der Wanderer über dem Nebelmeer*) — Caspar David Friedrich | c. 1818 | Hamburger Kunsthalle | `800×1024` (`0.781`, portrait) | Public Domain (`PD-US-expired` / `PD-Art-100`) | `https://commons.wikimedia.org/wiki/File:Caspar_David_Friedrich_-_Wanderer_above_the_sea_of_fog.jpg` | `4d387493a77ae358e34863960adb9bf946449e7de21149d3c8edb1072081c479` |
