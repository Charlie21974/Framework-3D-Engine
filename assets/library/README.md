# Framework Asset Library

Framework 3D Engine includes 148 PBR materials, 447 models, 16 HDR environments,
three rigged characters and four animation libraries. The installed collection is
about 1.9 GiB. [Poly Haven](https://polyhaven.com), [ambientCG](https://ambientcg.com),
[Quaternius](https://quaternius.com) and [Kay Lousberg](https://kaylousberg.itch.io) provide the assets under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Per-asset authors and
source links are in `ATTRIBUTION.md` and `library.json`.

## Layout
| Path | Contents |
|---|---|
| `library.json` | Manifest. It is generated, so don't edit it by hand. |
| `ATTRIBUTION.md` | Authors, sources and licenses. It is generated. |
| `materials/<id>/` | Material maps: 1K for every material, plus 2K for the 14 hero materials. |
| `models/<id>/` | glTF models, rigs and clip libraries, with their buffers and images. |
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

## Local CC0 packs

Place the following original ZIPs in `$env:USERPROFILE\Downloads` or pass
`-Archives D:\Packs`. Keep the brackets in the filenames.

- `Universal Base Characters[Standard].zip`
- `Universal Animation Library[Standard].zip`
- `Universal Animation Library 2[Standard].zip`
- `Stylized Nature MegaKit[Standard].zip`
- `KayKit_Dungeon_Pack_1.1_FREE.zip`
- `KayKit_ResourceBits_1.0_FREE.zip`

Use `-LocalOnly` to install just these packs or `-WebOnly` for the original web
collection. Both switches work with `-VerifyOnly`, which reads installed files
without opening any ZIPs. The browser skips uninstalled local entries. The
`1k` tier for local files preserves the pack's original textures and geometry.

## Maintaining the catalog

1. Add a CC0 entry to `$Curated` with Source, Id, Kind and Category. Hero adds 2K
   material maps. Include tags as needed.
2. Run `pwsh -File tools/fetch_library.ps1 -Refresh -Only my_id` to check a single
   entry. Run with `-Refresh` alone to regenerate the manifest and attribution.
   Network requests run sequentially with a delay. A failed asset stops publication.
   Use `-Refresh -Prune` only when intentionally removing unreferenced files.
3. Review the hashes, author credits, licenses and source links. Run `cargo test --locked`
   to check the catalog against the engine's map classifier.

For local releases, review each license and update the pinned hash and exact
source folders in `$packs`. Run the following sequence to retain the checked-in
web catalog, render 128 × 80 previews with the browser's CPU renderer and record
the preview hashes. The middle command imports each model and can take several minutes.

```powershell
pwsh -File tools/fetch_library.ps1 -Refresh -LocalOnly
cargo test --locked render_pack_thumbnails -- --ignored
pwsh -File tools/fetch_library.ps1 -Refresh -LocalOnly
pwsh -File tools/fetch_library.ps1 -VerifyOnly -LocalOnly
```

## Manifest schema (`format: "framework3d-library"`, `version: 1`)
```jsonc
{
  "format": "framework3d-library", "version": 1, "generated": "…Z", "generator": "tools/fetch_library.ps1",
  "assets": [{
    "id": "brick_wall_001",            // unique, [A-Za-z0-9_-]
    "name": "Brick Wall 001",
    "kind": "material",                // material | model | hdri | character | animation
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
- Characters and animations also use `model`. Animations list the GLB's `clips` in
  file order. The `_rm` IDs identify root-motion variants. `archive` records the ZIP
  `name`, its `sha256` and a `members` map from installed path to exact member path.
  Two Base Characters normal maps are installed under the extra `_png` names
  referenced by the original glTF files. The engine exposes the precise browser
  kind as `entry.catalog_kind` and dispatches glTF payloads as `Kind::Model`.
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
