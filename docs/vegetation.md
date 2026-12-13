# Terrain and vegetation

## Shape a terrain

Create terrain in the terrain tools. Set the noise amplitude to zero for a flat field. Use Raise and Lower to shape the ground, Smooth to soften changes and Noise to break up regular slopes. Flatten holds the elevation of the first hit for the stroke. Radius sets the brush footprint, falloff softens the edge and strength controls the rate. Terrain generation and erosion affect where slope- and height-limited plants can grow.

## Paint a path

Select Paint and the Path channel on a new terrain. Paint a strip to clear vegetation, then use Erase to restore it. Each channel stores a weight per heightfield sample. **Only on** multiplies coverage by the channel weight. **Not on** multiplies it by one minus the weight. You can use both, for example to grow flowers in painted clearings while keeping a footpath open.

New scatter layers inherit the grass exclusion, then an existing scatter exclusion, then channel zero if available. Saved layers retain their own settings. Changing an exclusion later affects just that layer. In scene data, use zero-based channel indices for placement.include and placement.exclude.

## Grass and scatter

Enable Grass in Vegetation. Density is the number of candidate blades per square metre at full coverage. Set the root and tip colors, height range in metres, blade width, stiffness and dry patch amount. Grass uses 4 m tiles. The renderer reduces density with distance and widens distant blades to preserve coverage. Blades keep their full segment count within a quarter of the near distance. Beyond that the count falls with projected size, to at least two, until three near distances, where blades become single triangles.

Add Fern, Flower or Bush layers independently. They use 8 m tiles. Density, slope in degrees, height in metres, blend widths, clumping, patch size and seed control placement for both grass and scatter. Changing a seed redistributes plants. Changing a model set preserves root positions. Increasing stiffness reduces wind sway. Moving interactors stamp a field which recovers over time.

## Wind

Grass and plants sample the same gusts at their roots. Broad fronts roll in the wind direction, roughly 14 metres apart. Raise **Gustiness** to increase the speed difference between crests and lulls. **Turbulence** adds direction changes and makes outer leaves flutter, especially near the top of a plant. The stem stays anchored and plant shadows follow the motion. Set **Speed** to zero to stop wind motion.

## Plant models

Install the [asset library](asset-library.md) for CC0 Poly Haven plants. Omitted or null `models` selects the following defaults, including for existing .fw3d and .mosswood files.

| Kind | Library IDs | Scale range |
| --- | --- | --- |
| Fern | fern_02 | 0.7–1.15 |
| Flower | flower_empodium, flower_ursinia, periwinkle_plant, flower_gazania, dandelion_01 | 0.8–1.2 |
| Bush | shrub_02, shrub_03, wild_rooibos_bush | 0.7–1.3 |

Use a list of IDs to override these sets or `[]` for procedural plants. The renderer chooses among the individual plants in the selected files. Scale multiplies dimensions in metres. Linear RGB `tint` multiplies model albedo and defaults to white. The separate `color` controls procedural plants. The renderer uses procedural shapes for the entire layer until all its models load. A missing library, unknown ID or failed import leaves that layer procedural and logs a warning per failed ID.

Plant meshes use mipmapped cutout color, normal and packed occlusion/roughness textures. Both sides receive light and sun shadows. Nearby models cast alpha-tested shadows when sun shadows are active. Plants drawn at full detail cast from the 50% level and other plants cast from the 10% level. Plants skip cascades whose slice starts beyond the plant shadow distance. Grass and procedural scatter do not cast into the cascades.

## Quality and limits

Choose `--grass-tier 0` through `--grass-tier 4`. Distances are in metres. The triangle budget counts model candidates before mask rejection and excludes repeated cascade draws.

| Tier | Density multiplier | Near | Grass end | Scatter end | Model shadows | Triangle budget |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.25 | 3 | 18 | 25 | off | 150,000 |
| 1 | 0.45 | 4.5 | 26 | 32 | 8 | 400,000 |
| 2 | 0.70 | 6 | 34 | 40 | 12 | 900,000 |
| 3 | 1 | 8 | 44 | 50 | 18 | 1,800,000 |
| 4 | 1.35 | 10 | 60 | 70 | 25 | 3,600,000 |

Near tiles can use full detail. Beyond Near, the target is about 25% of the original triangles, then about 6% beyond 40% of the scatter distance. Mesh simplification can retain extra triangles to protect leaf geometry. The renderer reserves low detail first, then upgrades nearby tiles as budget allows. Very dense layers can exhaust the budget and lose distant plants. Scatter density starts thinning at 1.5 times Near. Tier 0 disables the interaction field.

- One grass layer and up to three scatter layers share the terrain mask.
- Each scatter layer accepts up to eight nonempty IDs using lowercase ASCII letters, digits and underscores. The picker API lists installed single-atlas Nature/Plants models at 1k.
- Each grid addresses 65,536 tiles and up to 65,535 candidates per tile. The model path examines up to 65,536 candidates per frame across layers. Up to 16 interactors affect the field.

## AI editing

Pass a `vegetation` object to `lighting_set`. The engine's `vegetation_set` helper applies the patch. Omit grass to keep it or supply null to disable it. Supplying scatter replaces the whole list, so include all layers you want to keep. This example assumes a terrain with Path in channel zero.

```json
{
  "vegetation": {
    "wind": { "speed": 3, "direction_deg": 45 },
    "grass": { "placement": { "density": 180, "exclude": 0 } },
    "scatter": [
      { "kind": "Fern" },
      { "kind": "Flower", "models": ["flower_gazania"], "tint": [1, 0.95, 0.9] },
      { "kind": "Bush", "models": [] }
    ]
  }
}
```
