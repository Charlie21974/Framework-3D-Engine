# Asset library

Open **Content Browser → Library** or launch with `--library`. Search names, tags, clip names and authors, or filter by kind and category. Select an asset to see its resolution choices.

| Kind | Use |
| --- | --- |
| Material | Apply PBR maps to a selected unlocked mesh part. Defaults to 1K. |
| Model | Place a glTF model in the scene. Defaults to 1K. |
| Character | Place the rigged character's mesh. Find hair accessories under Models. |
| Animation | Hover the clip count to see the names. These entries are for browsing. Playback is separate. |
| HDRI | Use an equirectangular panorama as the scene environment. Defaults to 2K. |

## Install

The catalog and preview thumbnails ship with the checkout. Download the model, material and HDRI files from the worktree root on Windows with PowerShell 7, `curl.exe` and `tar.exe`.

```powershell
pwsh -File tools/fetch_library.ps1
pwsh -File tools/fetch_library.ps1 -Only fern_02
pwsh -File tools/fetch_library.ps1 -VerifyOnly
```

The first command installs web assets and six [local ZIP packs](../assets/library/README.md#local-cc0-packs). The script looks in your Downloads folder by default. Use `-Archives D:\Packs` for another folder, `-WebOnly` to install without the ZIPs or `-LocalOnly` to add them to an existing installation. The second downloads one asset. The third checks local files offline. The script stages downloads and checks SHA-256 hashes against the manifest. Set `FRAMEWORK3D_LIBRARY` to use another installation with its own `library.json`.

## Scene references

A scene stores a library model or material variant as a source reference with an ID and resolution. A material variant also records the mesh source. Library asset parts are rebuilt when the scene opens. The scene stores its library HDRI selection separately. If the library or a required asset is missing, loading the scene fails with an error. Scenes without library references can load independently.

The assets are CC0 1.0 from Poly Haven, ambientCG, Quaternius and Kay Lousberg. See the [per-asset credits and licences](../assets/library/ATTRIBUTION.md) and [catalog README](../assets/library/README.md).

See the [fetch script](../tools/fetch_library.ps1), [library loader](../src/library.rs), [Library tab](../src/ui/content.rs) and [scene storage](../src/storage.rs).
