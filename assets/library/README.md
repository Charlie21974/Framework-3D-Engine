# Framework Asset Library

A built-in collection of CC0 assets for Framework 3D Engine. It has 148 PBR materials,
70 glTF models and 16 HDR environments, about 1.5 GB in total. Everything comes from
[Poly Haven](https://polyhaven.com) and [ambientCG](https://ambientcg.com) under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Per-asset authors and
source links are in `ATTRIBUTION.md` and `library.json`.

## Layout
| Path | Contents |
|---|---|
| `library.json` | Manifest. It is generated, so don't edit it by hand. |
| `ATTRIBUTION.md` | Authors, sources and licenses. It is generated. |
| `materials/<id>/` | Material maps: 1K for every material, plus 2K for the 14 hero materials. |
| `models/<id>/` | glTF 1K models with `.bin` buffers and `textures/`. |
| `hdris/` | Equirectangular Radiance `.hdr` files at 1K, 2K and 4K. |
| `thumbs/<id>.png` | Offline preview thumbnails, 128 px. |

## Installing and checking the library

Run `pwsh -File tools/fetch_library.ps1` from the worktree root on Windows with PowerShell 7,
`curl.exe` and `tar.exe`. The catalog and previews ship in Git. Models, material maps
and panoramas are local downloads. Use `-Only fern_02` for one asset or `-VerifyOnly`
to check the installed files offline. The script reads the checked-in manifest, stages
each incomplete asset in a temporary directory, and installs only listed files whose
SHA-256 matches. A provider change can cause a verification failure. Review the
upstream change before updating the catalog.

The Library tab searches names, tags and authors. Filter by kind or category, then
place a model, apply a material to the selected unlocked mesh part, or choose an HDR
sky. Models and materials default to 1K and skies to 2K. Set `FRAMEWORK3D_LIBRARY`
to use a different installation containing its own manifest.

## Maintaining the catalog

1. Add a CC0 entry to `$Curated` with Source, Id, Kind and Category. Hero adds 2K
   material maps. Include tags as needed.
2. Run `pwsh -File tools/fetch_library.ps1 -Refresh -Only my_id` to check a single
   entry. Run with `-Refresh` alone to regenerate the manifest and attribution.
   Network requests run sequentially with a delay. A failed asset stops publication.
   Use `-Refresh -Prune` only when intentionally removing unreferenced files.
3. Review the hashes, author credits, licenses and source links. Run `cargo test --locked`
   to check the catalog against the engine's map classifier.

## Manifest schema (`format: "framework3d-library"`, `version: 1`)
```jsonc
{
  "format": "framework3d-library", "version": 1, "generated": "…Z", "generator": "tools/fetch_library.ps1",
  "assets": [{
    "id": "brick_wall_001",            // unique, [A-Za-z0-9_-]
    "name": "Brick Wall 001",
    "kind": "material",                // material | model | hdri
    "category": "Architecture/Brick & Stone",
    "tags": ["brick", "wall"],
    "license": "CC0-1.0",              // SPDX
    "authors": ["Rob Tuytel"],
    "provider": "Poly Haven",
    "source_url": "https://polyhaven.com/a/brick_wall_001",
    "size_m": [2.0, 2.0],              // materials [w, h]; models [w, h, d] Y-up; or null
    "preview": "thumbs/brick_wall_001.png",
    "sha256": { "thumbs/brick_wall_001.png": "…", … }, // all files including glTF buffers
    "files": {
      "1k": { "bytes": 1234,
              "maps": { "albedo": "…", "normal_gl": "…", "arm": "…", "displacement": "…" } },
      "2k": { … }
    },
    "sun": null                        // hdri only, see below
  }]
}
```
- Material map slots are `albedo`, `normal_gl`, `normal_dx`, `roughness`, `glossiness`,
  `metallic`, `ao`, `arm` (R = AO, G = roughness, B = metallic), `metallic_roughness`,
  `height`, `displacement`, `emissive`, `opacity` and `specular`.
- Model tiers have `model` (the glTF path) and `textures` (for information only).
- HDRI tiers have `hdri`. `sun` is `{direction: [x, y, z], elevation_deg, azimuth_deg,
  energy_fraction, estimated: true}`. It is estimated from the 1K panorama when one region
  within 4° holds at least 15 % of the light. The direction is in engine space (Y up)
  at `environment_rotation` 0, with azimuth measured from +X towards +Z. Studio, overcast
  and night skies have no estimate.
- All paths are relative to this folder. The engine rejects absolute paths and `..`.

## How the engine uses it
`src/library.rs` loads and validates this manifest, and it serves search, resolution
tiers and textures. Scenes store library assets as references (`source: {id, resolution}`)
and reload them when a scene is opened.
