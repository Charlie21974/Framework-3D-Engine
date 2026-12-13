#Requires -Version 7.0
<#
.SYNOPSIS
    Restores the Framework Asset Library using the checked-in SHA-256 hashes.

.DESCRIPTION
    By default, verifies and restores the manifest without modifying it.
    With -Refresh, imports the pinned local ZIPs in $packs and fetches web entries in $Curated
    below from Poly Haven (https://polyhaven.com) and ambientCG
    (https://ambientcg.com) into assets/library, then writes
    assets/library/library.json and assets/library/ATTRIBUTION.md.

    The script is idempotent: files that already exist with the expected size
    (and, for Poly Haven, the published MD5) are not downloaded again. Requests
    are sequential, identify the tool with a descriptive User-Agent and pause
    between calls. No personal information is sent.

    To add an asset, append an entry to $Curated (Source, Id, Kind, Category,
    optional Tags and Hero for a 2K material tier) and run the script with -Refresh.
    See assets/library/README.md for the manifest schema.

.PARAMETER Root
    Library directory. Defaults to assets/library next to this script's parent.

.PARAMETER DelayMs
    Pause after every network request, in milliseconds.

.PARAMETER Refresh
    Regenerate the catalog from the curated list instead of restoring pinned files.

.PARAMETER VerifyOnly
    Check local files without making network requests.

.PARAMETER Prune
    Delete files under Root that the regenerated manifest no longer references.

.PARAMETER Archives
    Directory containing the pinned Quaternius and KayKit zip files.
.PARAMETER WebOnly
    Restore or verify just the original web catalog.
.PARAMETER LocalOnly
    Select only local packs. With -Refresh, retain web entries without network access.

.PARAMETER Only
    Download only these curated IDs (for testing a new entry). The manifest is
    not rewritten in this mode.

.EXAMPLE
    pwsh tools/fetch_library.ps1

.EXAMPLE
    pwsh tools/fetch_library.ps1 -Only fern_02, Moss002
#>
[CmdletBinding()]
param(
    [string]$Root = (Join-Path (Split-Path $PSScriptRoot -Parent) 'assets/library'),
    [ValidateRange(0, 10000)]
    [int]$DelayMs = 250,
    [string]$Archives = (Join-Path $env:USERPROFILE 'Downloads'),
    [switch]$LocalOnly,
    [switch]$WebOnly,
    [switch]$Refresh,
    [switch]$VerifyOnly,
    [switch]$Prune,
    [string[]]$Only = @()
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$UserAgent = 'Framework3D-AssetLibrary/0.1 (tools/fetch_library.ps1)'
$License = 'CC0-1.0'
$LicenseUrl = 'https://creativecommons.org/publicdomain/zero/1.0/'

# ---------------------------------------------------------------------------
# Curated list. Kind: material | model | hdri. Hero materials also get 2K maps.
# Categories form the browser tree ("Group/Subgroup") and are shared by kinds.
# ---------------------------------------------------------------------------
$Curated = @(
    # Nature / Ground
    @{ Source = 'polyhaven'; Id = 'forest_ground_04'; Kind = 'material'; Category = 'Nature/Ground'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'forrest_ground_01'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'polyhaven'; Id = 'brown_mud_leaves_01'; Kind = 'material'; Category = 'Nature/Ground'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'forest_leaves_02'; Kind = 'material'; Category = 'Nature/Ground'; Hero = $true; Tags = @('fallen leaves') }
    @{ Source = 'polyhaven'; Id = 'forest_leaves_04'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('fallen leaves') }
    @{ Source = 'polyhaven'; Id = 'brown_mud_dry'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'polyhaven'; Id = 'rocks_ground_02'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'polyhaven'; Id = 'sparse_grass'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('grass') }
    @{ Source = 'polyhaven'; Id = 'leafy_grass'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('grass') }
    @{ Source = 'polyhaven'; Id = 'mud_cracked_dry_03'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'polyhaven'; Id = 'dirt_floor'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'ambientcg'; Id = 'Moss002'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'ambientcg'; Id = 'Grass004'; Kind = 'material'; Category = 'Nature/Ground' }
    # Nature / Rock
    @{ Source = 'polyhaven'; Id = 'rock_face_03'; Kind = 'material'; Category = 'Nature/Rock'; Hero = $true; Tags = @('cliff') }
    @{ Source = 'polyhaven'; Id = 'rock_boulder_dry'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'gray_rocks'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'lichen_rock'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('moss') }
    @{ Source = 'polyhaven'; Id = 'rocky_trail'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'rock_pitted_mossy'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('moss') }
    @{ Source = 'polyhaven'; Id = 'ganges_river_pebbles'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('pebbles') }
    @{ Source = 'polyhaven'; Id = 'gravel_stones'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'coast_sand_rocks_02'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('beach', 'cliff') }
    # Nature / Sand, snow and ice
    @{ Source = 'polyhaven'; Id = 'sand_01'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Hero = $true; Tags = @('beach') }
    @{ Source = 'polyhaven'; Id = 'coast_sand_01'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('beach') }
    @{ Source = 'polyhaven'; Id = 'snow_02'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Hero = $true }
    @{ Source = 'ambientcg'; Id = 'Snow006'; Kind = 'material'; Category = 'Nature/Sand & Snow' }
    @{ Source = 'ambientcg'; Id = 'Ice002'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('glass-ready', 'water-ready') }
    @{ Source = 'ambientcg'; Id = 'Ice003'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('glass-ready', 'water-ready') }
    # Nature / Trees and bark
    @{ Source = 'polyhaven'; Id = 'bark_brown_02'; Kind = 'material'; Category = 'Nature/Trees'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'bark_willow_02'; Kind = 'material'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'dead_tree_trunk_02'; Kind = 'model'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'dead_tree_trunk'; Kind = 'model'; Category = 'Nature/Trees'; Tags = @('log') }
    @{ Source = 'polyhaven'; Id = 'quiver_tree_02'; Kind = 'model'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'pine_sapling_small'; Kind = 'model'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'othonna_cerarioides'; Kind = 'model'; Category = 'Nature/Trees' }
    # Nature / Branches and roots
    @{ Source = 'polyhaven'; Id = 'pine_roots'; Kind = 'model'; Category = 'Nature/Branches & Roots' }
    @{ Source = 'polyhaven'; Id = 'dead_quiver_branch_01'; Kind = 'model'; Category = 'Nature/Branches & Roots' }
    # Nature / Plants
    @{ Source = 'polyhaven'; Id = 'fern_02'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'grass_medium_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'grass_bermuda_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'shrub_04'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('bush') }
    @{ Source = 'polyhaven'; Id = 'wild_rooibos_bush'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'moss_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'dandelion_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'flower_gazania'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'celandine_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'shrub_02'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('bush') }
    @{ Source = 'polyhaven'; Id = 'shrub_03'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('bush') }
    @{ Source = 'polyhaven'; Id = 'flower_empodium'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('flower') }
    @{ Source = 'polyhaven'; Id = 'flower_ursinia'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('flower') }
    @{ Source = 'polyhaven'; Id = 'periwinkle_plant'; Kind = 'model'; Category = 'Nature/Plants'; Tags = @('flower') }
    @{ Source = 'polyhaven'; Id = 'weed_plant_02'; Kind = 'model'; Category = 'Nature/Plants' }
    # Nature / Rock models
    @{ Source = 'polyhaven'; Id = 'rock_moss_set_02'; Kind = 'model'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'boulder_01'; Kind = 'model'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'namaqualand_boulder_02'; Kind = 'model'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'namaqualand_cliff_02'; Kind = 'model'; Category = 'Nature/Rock'; Tags = @('cliff') }
    @{ Source = 'polyhaven'; Id = 'mountainside'; Kind = 'model'; Category = 'Nature/Rock'; Tags = @('cliff') }
    # Architecture
    @{ Source = 'polyhaven'; Id = 'red_brick_03'; Kind = 'material'; Category = 'Architecture/Brick & Stone'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'brick_wall_001'; Kind = 'material'; Category = 'Architecture/Brick & Stone'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'castle_brick_02_red'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'medieval_blocks_03'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'stone_brick_wall_001'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'rustic_stone_wall_02'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'concrete_floor_worn_001'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'concrete_wall_003'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'beige_wall_001'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'grey_plaster'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'red_plaster_weathered'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'ambientcg'; Id = 'Concrete034'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'ambientcg'; Id = 'PaintedPlaster017'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'cobblestone_floor_04'; Kind = 'material'; Category = 'Architecture/Paving & Tiles'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'mossy_cobblestone'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'polyhaven'; Id = 'hexagonal_concrete_paving'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'polyhaven'; Id = 'floor_tiles_06'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'polyhaven'; Id = 'interior_tiles'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'polyhaven'; Id = 'granite_tile'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    # PavingStones138 also keeps its DirectX normal map to exercise and test the green-channel flip.
    @{ Source = 'ambientcg'; Id = 'PavingStones138'; Kind = 'material'; Category = 'Architecture/Paving & Tiles'; KeepDirectXNormal = $true }
    @{ Source = 'ambientcg'; Id = 'Tiles107'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'ambientcg'; Id = 'Marble012'; Kind = 'material'; Category = 'Architecture/Paving & Tiles' }
    @{ Source = 'polyhaven'; Id = 'clay_roof_tiles_02'; Kind = 'material'; Category = 'Architecture/Roofing' }
    @{ Source = 'polyhaven'; Id = 'roof_slates_02'; Kind = 'material'; Category = 'Architecture/Roofing' }
    @{ Source = 'ambientcg'; Id = 'Facade021A'; Kind = 'material'; Category = 'Architecture/Facades'; Tags = @('building', 'windows') }
    # Urban
    @{ Source = 'polyhaven'; Id = 'asphalt_02'; Kind = 'material'; Category = 'Urban/Roads'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'clean_asphalt'; Kind = 'material'; Category = 'Urban/Roads' }
    @{ Source = 'polyhaven'; Id = 'gravel_road'; Kind = 'material'; Category = 'Urban/Roads'; Tags = @('gravel') }
    @{ Source = 'polyhaven'; Id = 'street_lamp_01'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'concrete_road_barrier'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'fire_hydrant'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'metal_trash_can'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'painted_wooden_bench'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'stone_fire_pit'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'Barrel_01'; Kind = 'model'; Category = 'Urban/Containers' }
    @{ Source = 'polyhaven'; Id = 'wooden_crate_01'; Kind = 'model'; Category = 'Urban/Containers' }
    # Interior
    @{ Source = 'polyhaven'; Id = 'WoodenTable_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'round_wooden_table_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'sofa_02'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'modern_arm_chair_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'painted_wooden_chair_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'wooden_display_shelves_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'vintage_wooden_drawer_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'Lantern_01'; Kind = 'model'; Category = 'Interior/Decor' }
    @{ Source = 'polyhaven'; Id = 'ceramic_vase_01'; Kind = 'model'; Category = 'Interior/Decor' }
    @{ Source = 'polyhaven'; Id = 'marble_bust_01'; Kind = 'model'; Category = 'Interior/Decor' }
    @{ Source = 'polyhaven'; Id = 'potted_plant_02'; Kind = 'model'; Category = 'Interior/Decor' }
    # Surfaces
    @{ Source = 'polyhaven'; Id = 'wood_floor'; Kind = 'material'; Category = 'Surfaces/Wood'; Hero = $true }
    @{ Source = 'polyhaven'; Id = 'laminate_floor_02'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'weathered_brown_planks'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'oak_veneer_01'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'plywood'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'dark_wooden_planks'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'raw_plank_wall'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'ambientcg'; Id = 'WoodFloor041'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'metal_plate'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'rust_coarse_01'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'green_metal_rust'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'corrugated_iron'; Kind = 'material'; Category = 'Surfaces/Metal'; Tags = @('roofing') }
    @{ Source = 'polyhaven'; Id = 'blue_metal_plate'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'ambientcg'; Id = 'Metal049A'; Kind = 'material'; Category = 'Surfaces/Metal'; Hero = $true; Tags = @('steel') }
    @{ Source = 'ambientcg'; Id = 'Metal048A'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'ambientcg'; Id = 'Metal055A'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'ambientcg'; Id = 'DiamondPlate009'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'denmin_fabric_02'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather'; Tags = @('denim') }
    @{ Source = 'polyhaven'; Id = 'brown_leather'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'ambientcg'; Id = 'Carpet016'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'ambientcg'; Id = 'Leather037'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'ambientcg'; Id = 'Wicker010A'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'ambientcg'; Id = 'Plastic010'; Kind = 'material'; Category = 'Surfaces/Synthetic' }
    @{ Source = 'ambientcg'; Id = 'Plastic006'; Kind = 'material'; Category = 'Surfaces/Synthetic' }
    @{ Source = 'ambientcg'; Id = 'Rubber004'; Kind = 'material'; Category = 'Surfaces/Synthetic' }
    @{ Source = 'ambientcg'; Id = 'Lava004'; Kind = 'material'; Category = 'Surfaces/Special'; Tags = @('emissive') }
    # --- Expansion 2: more materials ---------------------------------------
    @{ Source = 'polyhaven'; Id = 'rock_ground_02'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'polyhaven'; Id = 'red_laterite_soil_stones'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('soil') }
    @{ Source = 'polyhaven'; Id = 'coast_land_rocks_01'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'ambientcg'; Id = 'Ground037'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'ambientcg'; Id = 'Ground054'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'ambientcg'; Id = 'Ground068'; Kind = 'material'; Category = 'Nature/Ground' }
    @{ Source = 'ambientcg'; Id = 'Grass001'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('grass') }
    @{ Source = 'ambientcg'; Id = 'Gravel022'; Kind = 'material'; Category = 'Nature/Ground'; Tags = @('gravel') }
    @{ Source = 'ambientcg'; Id = 'Moss001'; Kind = 'material'; Category = 'Nature/Moss'; Tags = @('moss') }
    @{ Source = 'ambientcg'; Id = 'Moss004'; Kind = 'material'; Category = 'Nature/Moss'; Tags = @('moss') }
    @{ Source = 'polyhaven'; Id = 'mossy_rock'; Kind = 'material'; Category = 'Nature/Moss'; Tags = @('moss', 'rock') }
    @{ Source = 'polyhaven'; Id = 'rock_01'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'rocky_terrain_02'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('terrain') }
    @{ Source = 'polyhaven'; Id = 'sandstone_cracks'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'aerial_rocks_02'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('terrain', 'aerial') }
    @{ Source = 'polyhaven'; Id = 'aerial_grass_rock'; Kind = 'material'; Category = 'Nature/Rock'; Tags = @('terrain', 'aerial', 'grass') }
    @{ Source = 'ambientcg'; Id = 'Rock030'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'ambientcg'; Id = 'Rock035'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'ambientcg'; Id = 'Rock051'; Kind = 'material'; Category = 'Nature/Rock' }
    @{ Source = 'polyhaven'; Id = 'gravelly_sand'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('beach', 'gravel') }
    @{ Source = 'polyhaven'; Id = 'sandy_gravel_02'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('gravel') }
    @{ Source = 'polyhaven'; Id = 'snow_01'; Kind = 'material'; Category = 'Nature/Sand & Snow' }
    @{ Source = 'polyhaven'; Id = 'snow_03'; Kind = 'material'; Category = 'Nature/Sand & Snow' }
    @{ Source = 'polyhaven'; Id = 'snow_field_aerial'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('terrain', 'aerial') }
    @{ Source = 'polyhaven'; Id = 'asphalt_snow'; Kind = 'material'; Category = 'Nature/Sand & Snow'; Tags = @('road') }
    @{ Source = 'ambientcg'; Id = 'Snow010A'; Kind = 'material'; Category = 'Nature/Sand & Snow' }
    @{ Source = 'polyhaven'; Id = 'bark_brown_01'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'polyhaven'; Id = 'pine_bark'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'polyhaven'; Id = 'tree_bark_03'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'polyhaven'; Id = 'palm_tree_bark'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'ambientcg'; Id = 'Bark007'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'ambientcg'; Id = 'Bark012'; Kind = 'material'; Category = 'Nature/Trees'; Tags = @('bark') }
    @{ Source = 'polyhaven'; Id = 'red_brick'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'brick_4'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'red_bricks_04'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'factory_brick'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'medieval_red_brick'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'sandstone_blocks_05'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'ambientcg'; Id = 'Bricks076A'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'ambientcg'; Id = 'Bricks090'; Kind = 'material'; Category = 'Architecture/Brick & Stone' }
    @{ Source = 'polyhaven'; Id = 'painted_plaster_wall'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'plastered_wall'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'concrete_layers_02'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'beige_wall_002'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'ambientcg'; Id = 'Plaster001'; Kind = 'material'; Category = 'Architecture/Concrete & Plaster' }
    @{ Source = 'polyhaven'; Id = 'wood_table_001'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'rough_wood'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'dark_wood'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'brown_planks_03'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'wood_planks_dirt'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'ambientcg'; Id = 'Wood049'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'ambientcg'; Id = 'Planks021'; Kind = 'material'; Category = 'Surfaces/Wood' }
    @{ Source = 'polyhaven'; Id = 'rusty_metal_02'; Kind = 'material'; Category = 'Surfaces/Metal'; Tags = @('rust') }
    @{ Source = 'polyhaven'; Id = 'rusty_metal_sheet'; Kind = 'material'; Category = 'Surfaces/Metal'; Tags = @('rust') }
    @{ Source = 'polyhaven'; Id = 'metal_plate_02'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'painted_metal_shutter'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'corrugated_iron_02'; Kind = 'material'; Category = 'Surfaces/Metal'; Tags = @('roofing') }
    @{ Source = 'ambientcg'; Id = 'Metal032'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'ambientcg'; Id = 'Metal046B'; Kind = 'material'; Category = 'Surfaces/Metal' }
    @{ Source = 'polyhaven'; Id = 'leather_white'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'polyhaven'; Id = 'denim_fabric'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather'; Tags = @('denim') }
    @{ Source = 'polyhaven'; Id = 'dirty_carpet'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather'; Tags = @('carpet') }
    @{ Source = 'ambientcg'; Id = 'Fabric048'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    @{ Source = 'ambientcg'; Id = 'Fabric062'; Kind = 'material'; Category = 'Surfaces/Fabric & Leather' }
    # --- Expansion 2: more models ------------------------------------------
    @{ Source = 'polyhaven'; Id = 'island_tree_01'; Kind = 'model'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'island_tree_02'; Kind = 'model'; Category = 'Nature/Trees' }
    @{ Source = 'polyhaven'; Id = 'fir_sapling_medium'; Kind = 'model'; Category = 'Nature/Trees'; Tags = @('conifer') }
    @{ Source = 'polyhaven'; Id = 'searsia_lucida'; Kind = 'model'; Category = 'Nature/Trees'; Tags = @('bush') }
    @{ Source = 'polyhaven'; Id = 'dry_branches_medium_01'; Kind = 'model'; Category = 'Nature/Branches & Roots' }
    @{ Source = 'polyhaven'; Id = 'grass_medium_02'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'shrub_sorrel_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'nettle_plant'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'anthurium_botany_01'; Kind = 'model'; Category = 'Nature/Plants' }
    @{ Source = 'polyhaven'; Id = 'rock_moss_set_01'; Kind = 'model'; Category = 'Nature/Rock'; Tags = @('moss') }
    @{ Source = 'polyhaven'; Id = 'coastal_cliff_04'; Kind = 'model'; Category = 'Nature/Rock'; Tags = @('cliff') }
    @{ Source = 'polyhaven'; Id = 'potted_plant_01'; Kind = 'model'; Category = 'Interior/Decor' }
    @{ Source = 'polyhaven'; Id = 'potted_plant_04'; Kind = 'model'; Category = 'Interior/Decor'; Tags = @('succulent') }
    @{ Source = 'polyhaven'; Id = 'brass_vase_03'; Kind = 'model'; Category = 'Interior/Decor' }
    @{ Source = 'polyhaven'; Id = 'Chandelier_01'; Kind = 'model'; Category = 'Interior/Decor'; Tags = @('lighting') }
    @{ Source = 'polyhaven'; Id = 'concrete_cat_statue'; Kind = 'model'; Category = 'Interior/Decor'; Tags = @('statue') }
    @{ Source = 'polyhaven'; Id = 'horse_statue_01'; Kind = 'model'; Category = 'Interior/Decor'; Tags = @('statue') }
    @{ Source = 'polyhaven'; Id = 'wine_bottles_01'; Kind = 'model'; Category = 'Interior/Decor'; Tags = @('glass') }
    @{ Source = 'polyhaven'; Id = 'wooden_table_02'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'coffee_table_round_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'GreenChair_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'plastic_monobloc_chair_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'steel_frame_shelves_01'; Kind = 'model'; Category = 'Interior/Furniture' }
    @{ Source = 'polyhaven'; Id = 'wooden_picnic_table'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'outdoor_table_chair_set_01'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'WetFloorSign_01'; Kind = 'model'; Category = 'Urban/Street Props' }
    @{ Source = 'polyhaven'; Id = 'treasure_chest'; Kind = 'model'; Category = 'Urban/Containers' }
    @{ Source = 'polyhaven'; Id = 'cardboard_box_01'; Kind = 'model'; Category = 'Urban/Containers' }
    @{ Source = 'polyhaven'; Id = 'Barrel_02'; Kind = 'model'; Category = 'Urban/Containers' }
    @{ Source = 'polyhaven'; Id = 'wine_barrel_01'; Kind = 'model'; Category = 'Urban/Containers' }
    # Environments (HDRI panoramas: 1K for previews and sun estimation, 2K for the
    # viewport, 4K for high-quality captures). Category = sky picker group.
    @{ Source = 'polyhaven'; Id = 'noon_grass'; Kind = 'hdri'; Category = 'Environment/Clear Day' }
    @{ Source = 'polyhaven'; Id = 'kloofendal_48d_partly_cloudy_puresky'; Kind = 'hdri'; Category = 'Environment/Clear Day'; Tags = @('pure sky') }
    @{ Source = 'polyhaven'; Id = 'lilienstein'; Kind = 'hdri'; Category = 'Environment/Sunrise & Sunset'; Tags = @('sunset', 'golden hour') }
    @{ Source = 'polyhaven'; Id = 'spruit_sunrise'; Kind = 'hdri'; Category = 'Environment/Sunrise & Sunset'; Tags = @('sunrise') }
    @{ Source = 'polyhaven'; Id = 'overcast_soil_puresky'; Kind = 'hdri'; Category = 'Environment/Overcast'; Tags = @('pure sky') }
    @{ Source = 'polyhaven'; Id = 'mud_road_puresky'; Kind = 'hdri'; Category = 'Environment/Overcast'; Tags = @('pure sky') }
    @{ Source = 'polyhaven'; Id = 'qwantani_dusk_2'; Kind = 'hdri'; Category = 'Environment/Night'; Tags = @('dusk', 'blue hour') }
    @{ Source = 'polyhaven'; Id = 'moonless_golf'; Kind = 'hdri'; Category = 'Environment/Night'; Tags = @('stars') }
    @{ Source = 'polyhaven'; Id = 'misty_pines'; Kind = 'hdri'; Category = 'Environment/Forest'; Tags = @('fog') }
    @{ Source = 'polyhaven'; Id = 'je_gray_02'; Kind = 'hdri'; Category = 'Environment/Forest' }
    @{ Source = 'polyhaven'; Id = 'golden_gate_hills'; Kind = 'hdri'; Category = 'Environment/Mountains' }
    @{ Source = 'polyhaven'; Id = 'kloppenheim_06'; Kind = 'hdri'; Category = 'Environment/Mountains'; Tags = @('sunset') }
    @{ Source = 'polyhaven'; Id = 'goegap'; Kind = 'hdri'; Category = 'Environment/Desert & Field'; Tags = @('desert') }
    @{ Source = 'polyhaven'; Id = 'studio_small_09'; Kind = 'hdri'; Category = 'Environment/Studio' }
    @{ Source = 'polyhaven'; Id = 'brown_photostudio_02'; Kind = 'hdri'; Category = 'Environment/Studio' }
    @{ Source = 'polyhaven'; Id = 'urban_street_04'; Kind = 'hdri'; Category = 'Environment/Urban' }
)

# HDRI resolutions to download. The first is used for previews and sun estimation.
$HdriResolutions = @('1k', '2k', '4k')

# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------
function Invoke-Curl([string]$Url, [string]$OutFile) {
    $arguments = @('-sS', '-f', '-L', '--retry', '3', '--retry-delay', '2', '--connect-timeout', '30', '-A', $UserAgent, '-o', $OutFile, $Url)
    & curl.exe @arguments
    $code = $LASTEXITCODE
    if ($DelayMs -gt 0) { Start-Sleep -Milliseconds $DelayMs }
    if ($code -ne 0) { throw "Download failed (curl exit $code): $Url" }
}

function Get-Json([string]$Url) {
    $temporary = [IO.Path]::GetTempFileName()
    try {
        Invoke-Curl $Url $temporary
        return Get-Content -LiteralPath $temporary -Raw | ConvertFrom-Json -AsHashtable
    }
    finally {
        Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
    }
}

function Assert-RelativePath([string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path) -or [IO.Path]::IsPathRooted($Path) -or $Path -match '(^|[\\/])\.\.([\\/]|$)' -or $Path -match ':') {
        throw "Refusing unsafe relative path '$Path'"
    }
}

# Downloads Url to Root/Relative unless an identical file is already present.
function Save-LibraryFile([string]$Url, [string]$Relative, [long]$Size = -1, [string]$Md5 = '') {
    Assert-RelativePath $Relative
    $target = Join-Path $Root $Relative
    if (Test-Path -LiteralPath $target) {
        $existing = Get-Item -LiteralPath $target
        $sizeOk = $Size -lt 0 -or $existing.Length -eq $Size
        $hashOk = -not $Md5 -or (Get-FileHash -LiteralPath $target -Algorithm MD5).Hash -eq $Md5.ToUpperInvariant()
        if ($sizeOk -and $hashOk) { return $existing.Length }
    }
    New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
    $partial = "$target.part"
    Invoke-Curl $Url $partial
    $length = (Get-Item -LiteralPath $partial).Length
    if ($Size -ge 0 -and $length -ne $Size) {
        Remove-Item -LiteralPath $partial -Force
        throw "Size mismatch for $Url (expected $Size, got $length)"
    }
    if ($Md5 -and (Get-FileHash -LiteralPath $partial -Algorithm MD5).Hash -ne $Md5.ToUpperInvariant()) {
        Remove-Item -LiteralPath $partial -Force
        throw "Checksum mismatch for $Url"
    }
    Move-Item -LiteralPath $partial -Destination $target -Force
    Write-Host "  downloaded $Relative ($([math]::Round($length / 1KB)) KiB)"
    return $length
}

function Get-UrlFileName([string]$Url) {
    $name = [Uri]::UnescapeDataString([IO.Path]::GetFileName(([Uri]$Url).AbsolutePath))
    Assert-RelativePath $name
    return $name
}

function Format-Metres([double]$Value) { [math]::Round($Value, 3) }

# ---------------------------------------------------------------------------
# Poly Haven
# ---------------------------------------------------------------------------
$PolyHavenCatalog = $null
function Get-PolyHavenInfo([string]$Id) {
    if ($null -eq $script:PolyHavenCatalog) {
        Write-Host 'Reading the Poly Haven catalog'
        $script:PolyHavenCatalog = @{}
        foreach ($type in 'textures', 'models', 'hdris') {
            $assets = Get-Json "https://api.polyhaven.com/assets?t=$type"
            foreach ($key in $assets.Keys) { $script:PolyHavenCatalog[$key] = $assets[$key] }
        }
    }
    $info = $script:PolyHavenCatalog[$Id]
    if ($null -eq $info) { throw "Poly Haven has no asset '$Id'" }
    return $info
}

function Select-PolyHavenFile($Files, [string]$Key, [string]$Resolution, [string[]]$Formats) {
    if (-not $Files.ContainsKey($Key) -or -not $Files[$Key].ContainsKey($Resolution)) { return $null }
    foreach ($format in $Formats) {
        if ($Files[$Key][$Resolution].ContainsKey($format)) { return $Files[$Key][$Resolution][$format] }
    }
    return $null
}

function New-Entry($Item, [string]$Name, [string[]]$Authors, [string]$Provider, [string]$SourceUrl, [string[]]$Tags, $Size) {
    $tags = @($Tags + @($Item['Tags'] | Where-Object { $_ })) |
        ForEach-Object { $_.ToString().Trim().ToLowerInvariant() } |
        Where-Object { $_ -and $_ -notmatch '^\d+$' -and $_ -ne $Item.Id.ToLowerInvariant() -and $_ -notlike 'collection:*' } |
        Sort-Object -Unique
    return [ordered]@{
        id         = $Item.Id
        name       = $Name
        kind       = $Item.Kind
        category   = $Item.Category
        tags       = @($tags)
        license    = $License
        authors    = @($Authors)
        provider   = $Provider
        source_url = $SourceUrl
        size_m     = $Size
        preview    = $null
        files      = [ordered]@{}
    }
}

function Add-PolyHavenAsset($Item) {
    $id = $Item.Id
    $info = Get-PolyHavenInfo $id
    $files = Get-Json "https://api.polyhaven.com/files/$id"
    $dimensions = @($info['dimensions'] | Where-Object { $null -ne $_ })
    $size = $null
    if ($Item.Kind -eq 'material' -and $dimensions.Count -ge 2) {
        $size = @((Format-Metres ($dimensions[0] / 1000)), (Format-Metres ($dimensions[1] / 1000)))
    }
    elseif ($Item.Kind -eq 'model' -and $dimensions.Count -ge 3) {
        # Poly Haven lists Blender (Z-up) extents; store engine Y-up order: width, height, depth.
        $size = @((Format-Metres ($dimensions[0] / 1000)), (Format-Metres ($dimensions[2] / 1000)), (Format-Metres ($dimensions[1] / 1000)))
    }
    $tags = @($info['tags']) + @($info['categories'])
    $entry = New-Entry $Item $info['name'] @($info['authors'].Keys | Sort-Object) 'Poly Haven' "https://polyhaven.com/a/$id" $tags $size

    switch ($Item.Kind) {
        'material' {
            $resolutions = @('1k')
            if ($Item['Hero']) { $resolutions += '2k' }
            foreach ($resolution in $resolutions) {
                $plan = [ordered]@{ albedo = 'Diffuse'; normal_gl = 'nor_gl' }
                if ($files.ContainsKey('arm')) { $plan.arm = 'arm' }
                else {
                    $plan.roughness = 'Rough'
                    $plan.ao = 'AO'
                    if ($files.ContainsKey('Metal')) { $plan.metallic = 'Metal' }
                }
                $plan.displacement = 'Displacement'
                foreach ($key in 'Alpha', 'Mask') { if ($files.ContainsKey($key)) { $plan.opacity = $key; break } }
                $maps = [ordered]@{}
                $bytes = 0L
                foreach ($slot in $plan.Keys) {
                    $file = Select-PolyHavenFile $files $plan[$slot] $resolution @('jpg', 'png')
                    if ($null -eq $file) {
                        if ($slot -in 'albedo', 'normal_gl') { throw "$id has no $($plan[$slot]) map at $resolution" }
                        continue
                    }
                    $relative = "materials/$id/$(Get-UrlFileName $file.url)"
                    $bytes += Save-LibraryFile $file.url $relative $file.size $file.md5
                    $maps[$slot] = $relative
                }
                $entry.files[$resolution] = [ordered]@{ bytes = $bytes; maps = $maps }
            }
        }
        'model' {
            $gltf = $files['gltf']['1k']['gltf']
            $folder = "models/$id"
            $model = "$folder/$(Get-UrlFileName $gltf.url)"
            $bytes = Save-LibraryFile $gltf.url $model $gltf.size $gltf.md5
            $textures = [Collections.Generic.List[string]]::new()
            foreach ($include in $gltf.include.GetEnumerator() | Sort-Object Key) {
                Assert-RelativePath $include.Key
                $relative = "$folder/$($include.Key -replace '\\', '/')"
                $bytes += Save-LibraryFile $include.Value.url $relative $include.Value.size $include.Value.md5
                if ($include.Key -notlike '*.bin') { $textures.Add($relative) }
            }
            # Poly Haven's JPEG glTF variants drop the alpha channel of foliage; keep the
            # separate alpha masks beside the textures so the importer can restore cutouts.
            foreach ($key in $files.Keys | Where-Object { $_ -match 'alpha' } | Sort-Object) {
                $file = Select-PolyHavenFile $files $key '1k' @('png', 'jpg')
                if ($null -eq $file) { continue }
                $relative = "$folder/textures/$(Get-UrlFileName $file.url)"
                $bytes += Save-LibraryFile $file.url $relative $file.size $file.md5
                $textures.Add($relative)
            }
            $entry.files['1k'] = [ordered]@{ bytes = $bytes; model = $model; textures = @($textures) }
        }
        'hdri' {
            foreach ($resolution in $HdriResolutions) {
                $file = Select-PolyHavenFile $files 'hdri' $resolution @('hdr')
                if ($null -eq $file) { throw "$id has no $resolution HDR file" }
                $relative = "hdris/$(Get-UrlFileName $file.url)"
                $bytes = Save-LibraryFile $file.url $relative $file.size $file.md5
                $entry.files[$resolution] = [ordered]@{ bytes = $bytes; hdri = $relative }
            }
            $entry.sun = $null
            if ($Item.Category -notlike '*/Studio') {
                $smallest = Join-Path $Root $entry.files[$HdriResolutions[0]].hdri
                $sun = [Framework3D.SunEstimator]::Estimate($smallest)
                if ($null -ne $sun) {
                    $entry.sun = [ordered]@{
                        direction       = @([math]::Round($sun[0], 4), [math]::Round($sun[1], 4), [math]::Round($sun[2], 4))
                        elevation_deg   = [math]::Round($sun[3], 1)
                        azimuth_deg     = [math]::Round($sun[4], 1)
                        energy_fraction = [math]::Round($sun[5], 3)
                        estimated       = $true
                    }
                }
            }
        }
    }
    $preview = "thumbs/$id.png"
    [void](Save-LibraryFile "https://cdn.polyhaven.com/asset_img/thumbs/$id.png?height=128" $preview)
    $entry.preview = $preview
    return $entry
}

# ---------------------------------------------------------------------------
# ambientCG
# ---------------------------------------------------------------------------
$AmbientSlots = [ordered]@{
    Color            = 'albedo'
    NormalGL         = 'normal_gl'
    NormalDX         = 'normal_dx'
    Roughness        = 'roughness'
    Metalness        = 'metallic'
    AmbientOcclusion = 'ao'
    Displacement     = 'displacement'
    Opacity          = 'opacity'
    Emission         = 'emissive'
}

function Add-AmbientCgAsset($Item) {
    $id = $Item.Id
    if ($Item.Kind -ne 'material') { throw "Only ambientCG materials are supported ($id)" }
    $query = "https://ambientcg.com/api/v2/full_json?id=$([Uri]::EscapeDataString($id))&include=tagData,displayData,dimensionsData,downloadData,previewData"
    $result = Get-Json $query
    $asset = @($result['foundAssets'] | Where-Object { $_['assetId'] -eq $id }) | Select-Object -First 1
    if ($null -eq $asset) { throw "ambientCG has no asset '$id'" }
    $size = $null
    if ($asset['dimensionX'] -gt 0 -and $asset['dimensionY'] -gt 0) {
        # ambientCG publishes physical dimensions in centimetres.
        $size = @((Format-Metres ($asset['dimensionX'] / 100)), (Format-Metres ($asset['dimensionY'] / 100)))
    }
    $tags = @($asset['tags']) + @($asset['displayCategory'])
    $entry = New-Entry $Item $asset['displayName'] @('ambientCG') 'ambientCG' "https://ambientcg.com/view?id=$id" $tags $size
    $downloads = @($asset['downloadFolders']['default']['downloadFiletypeCategories']['zip']['downloads'])
    $resolutions = @('1k')
    if ($Item['Hero']) { $resolutions += '2k' }
    foreach ($resolution in $resolutions) {
        $attribute = "$($resolution.ToUpperInvariant())-JPG"
        $download = $downloads | Where-Object { $_['attribute'] -eq $attribute } | Select-Object -First 1
        if ($null -eq $download) { throw "$id has no $attribute download" }
        $folder = "materials/$id"
        $prefix = "${id}_$attribute"
        $maps = [ordered]@{}
        $bytes = 0L
        $wanted = @($AmbientSlots.Keys | Where-Object { $_ -ne 'NormalDX' -or $Item['KeepDirectXNormal'] })
        $present = @($wanted | Where-Object { Test-Path -LiteralPath (Join-Path $Root "$folder/${prefix}_$_.jpg") })
        if ($present.Count -lt 2) {
            # Extract into a fresh, empty directory and copy only the map images.
            $staging = Join-Path ([IO.Path]::GetTempPath()) "framework3d-acg-$([guid]::NewGuid().ToString('N'))"
            New-Item -ItemType Directory -Path $staging | Out-Null
            try {
                $zip = Join-Path $staging 'download.zip'
                Invoke-Curl $download['downloadLink'] $zip
                if ($download['size'] -and (Get-Item -LiteralPath $zip).Length -ne $download['size']) {
                    throw "Size mismatch for $($download['downloadLink'])"
                }
                $extracted = Join-Path $staging 'files'
                New-Item -ItemType Directory -Path $extracted | Out-Null
                & tar.exe -xf $zip -C $extracted
                if ($LASTEXITCODE -ne 0) { throw "Could not extract $($download['fileName'])" }
                New-Item -ItemType Directory -Force -Path (Join-Path $Root $folder) | Out-Null
                foreach ($suffix in $wanted) {
                    $name = "${prefix}_$suffix.jpg"
                    $source = Get-ChildItem -LiteralPath $extracted -Recurse -File | Where-Object { $_.Name -eq $name } | Select-Object -First 1
                    if ($source) {
                        Copy-Item -LiteralPath $source.FullName -Destination (Join-Path $Root "$folder/$name") -Force
                        Write-Host "  extracted $folder/$name"
                    }
                }
            }
            finally {
                Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
        foreach ($suffix in $wanted) {
            $relative = "$folder/${prefix}_$suffix.jpg"
            $path = Join-Path $Root $relative
            if (Test-Path -LiteralPath $path) {
                $maps[$AmbientSlots[$suffix]] = $relative
                $bytes += (Get-Item -LiteralPath $path).Length
            }
        }
        if (-not $maps.Contains('albedo') -or -not $maps.Contains('normal_gl')) { throw "$id $resolution lacks color or OpenGL normal maps" }
        $entry.files[$resolution] = [ordered]@{ bytes = $bytes; maps = $maps }
    }
    $previewUrl = $asset['previewImage']['128-PNG']
    if ($previewUrl) {
        $preview = "thumbs/$id.png"
        [void](Save-LibraryFile $previewUrl $preview)
        $entry.preview = $preview
    }
    return $entry
}

# ---------------------------------------------------------------------------
function Get-EntryHashes($Entry, [string]$Directory) {
    $paths = @(
        if ($Entry.preview) { $Entry.preview }
        foreach ($tier in $Entry.files.Values) {
            if ($tier.Contains('maps')) { $tier.maps.Values }
            if ($tier.Contains('hdri')) { $tier.hdri }
            if ($tier.Contains('model')) {
                $tier.model
                $tier.textures
                Assert-RelativePath $tier.model
                $model = Get-Content -LiteralPath (Join-Path $Directory $tier.model) -Raw | ConvertFrom-Json -AsHashtable
                foreach ($buffer in $model.buffers) {
                    "$(Split-Path $tier.model -Parent)/$($buffer.uri)" -replace '\\', '/'
                }
            }
        }
    )
    $hashes = [ordered]@{}
    foreach ($path in ($paths | Sort-Object -Unique)) {
        Assert-RelativePath $path
        $hashes[$path] = (Get-FileHash -LiteralPath (Join-Path $Directory $path) -Algorithm SHA256).Hash
    }
    return $hashes
}

# Pinned local releases. Only glTF roots in the named folders and their
# explicitly referenced buffers/images enter the member list.
$packs = @(
    @{
        Zip = 'Universal Base Characters[Standard].zip'
        Hash = 'FDBF1804C90DFC1EA03E992BFF7DA2DFD1A79318E13270A660180F9308455F40'
        Page = 'universalbasecharacters'
        Folders = @{
            'Universal Base Characters[Standard]/Base Characters/Godot - UE' = @('q', 'character', 'Characters/Quaternius', 'rigged humanoid')
            'Universal Base Characters[Standard]/Hairstyles/Origin at 0/glTF (Godot)' = @('q_hair', 'model', 'Characters/Hairstyles', 'hair accessory')
            'Universal Base Characters[Standard]/Hairstyles/Rigged to Head Bone/glTF (Godot -Unreal)' = @('q_head', 'model', 'Characters/Rigged Hairstyles', 'hair accessory rigged')
        }
    }
    @{
        Zip = 'Universal Animation Library[Standard].zip'
        Hash = 'CC73FC4E495B82958207316596317A3F40B9FA38065BDE1027937452DA537724'
        Page = 'universalanimationlibrary'
        Folders = @{
            'Universal Animation Library[Standard]/Unreal-Godot' = @('q', 'animation', 'Animations/Quaternius UAL', 'humanoid animation')
        }
    }
    @{
        Zip = 'Universal Animation Library 2[Standard].zip'
        Hash = '4008EA208A604773A2B2177D965F0F5D3195498B5BF838C3F5785D68E95F2A68'
        Page = 'universalanimationlibrary2'
        Folders = @{
            'Universal Animation Library 2[Standard]/Unreal-Godot' = @('q', 'animation', 'Animations/Quaternius UAL', 'humanoid animation')
            'Universal Animation Library 2[Standard]/Female Mannequin/Unreal-Godot' = @('q', 'character', 'Characters/Quaternius', 'rigged female humanoid')
        }
    }
    @{
        Zip = 'Stylized Nature MegaKit[Standard].zip'
        Hash = '298F6732B872E4CF7B30E6E7ABF9641C7F6DC6B326DF37AC089533ED7E3D58C9'
        Page = 'stylizednaturemegakit'
        Folders = @{ 'glTF' = @('q_nature', 'model', 'Stylized/Nature', 'nature stylized') }
    }
    @{
        Zip = 'KayKit_Dungeon_Pack_1.1_FREE.zip'
        Hash = '6ACB859D1AEFAE074F937D1E6F13656A7312B2BDB6D9F1232EBDADE8D93D6A1C'
        Page = 'kaykit-dungeon-pack'
        Folders = @{ 'KayKit_Dungeon_Pack_1.1_FREE/Assets/gltf' = @('kay_dungeon', 'model', 'Stylized/Dungeon', 'kaykit dungeon stylized') }
    }
    @{
        Zip = 'KayKit_ResourceBits_1.0_FREE.zip'
        Hash = '7056F1310896A4612A67703FD6D5AF389FCCCDEB46DF0A89E2322AA8E3BCFCF7'
        Page = 'resource-bits'
        Folders = @{ 'KayKit_ResourceBits_1.0_FREE/Assets/gltf' = @('kay_resource', 'model', 'Stylized/Resources', 'kaykit resource stylized') }
    }
)

function Assert-ArchiveMember([string]$Path) {
    Assert-RelativePath $Path
    if ($Path.StartsWith('/') -or $Path.Contains('..') -or $Path -match '[\\<>|"?*]|(?:^|/)(?:[. ]*/|[^/]*[. ]/)' -or
        $Path -notmatch '\.(gltf|glb|bin|png|jpg|txt)$') {
        throw "Refusing archive member '$Path'"
    }
}

# Keep the verified stream open for the entire batch, including extraction.
$opened = @{}
function Open-Pack([string]$Name, [string]$Hash) {
    Assert-RelativePath $Name
    if ($Name -notmatch '^[^\\/]+\.zip$') { throw "Invalid archive name '$Name'" }
    if (!$opened.ContainsKey($Name)) {
        $stream = [IO.File]::OpenRead((Join-Path $Archives $Name))
        try {
            $actual = (Get-FileHash -InputStream $stream).Hash
            if ($actual -ne $Hash) { throw "SHA-256 mismatch for $Name" }
            $stream.Position = 0
            $opened[$Name] = @{ Hash = $actual; Zip = [IO.Compression.ZipArchive]::new($stream) }
        } catch { $stream.Dispose(); throw }
    }
    if ($opened[$Name].Hash -ne $Hash) { throw "Conflicting hash for $Name" }
    return $opened[$Name].Zip
}

function Copy-PackMembers($Entry, [string]$Stage) {
    $source = $Entry.archive
    $zip = Open-Pack $source.name $source.sha256
    foreach ($pair in $source.members.GetEnumerator()) {
        Assert-ArchiveMember $pair.Value
        Assert-ArchiveMember $pair.Key
        if (!$pair.Key.StartsWith("models/$($Entry.id)/") -or
            $pair.Key.Substring("models/$($Entry.id)/".Length).Contains('/')) {
            throw "Unexpected archive destination $($pair.Key)"
        }
        $member = $zip.GetEntry($pair.Value)
        if (!$member) { throw "Missing member '$($pair.Value)' in $($source.name)" }
        $file = Join-Path $Stage $pair.Key
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file))
        [IO.Compression.ZipFileExtensions]::ExtractToFile($member, $file)
    }
}

function Read-GltfJson($Member) {
    Assert-ArchiveMember $Member.FullName
    $stream = $Member.Open()
    try {
        if ($Member.Name.EndsWith('.glb')) {
            $reader = [IO.BinaryReader]::new($stream)
            if ($reader.ReadUInt32() -ne 0x46546C67 -or $reader.ReadUInt32() -ne 2 -or
                $reader.ReadUInt32() -ne $Member.Length) { throw 'Invalid GLB header' }
            $length = $reader.ReadUInt32()
            if ($reader.ReadUInt32() -ne 0x4E4F534A) { throw 'Expected GLB JSON chunk' }
            $json = [Text.Encoding]::UTF8.GetString($reader.ReadBytes($length))
        } else {
            $json = [IO.StreamReader]::new($stream).ReadToEnd()
        }
        return $json | ConvertFrom-Json -AsHashtable -Depth 100
    } finally { $stream.Dispose() }
}

function Get-PackEntries($Pack) {
    $zip = Open-Pack $Pack.Zip $Pack.Hash
    if ($Pack.Zip.StartsWith('KayKit')) {
        $provider = 'KayKit'; $author = 'Kay Lousberg'
        $url = "https://kaylousberg.itch.io/$($Pack.Page)"
    } else {
        $provider = $author = 'Quaternius'
        $url = "https://quaternius.com/packs/$($Pack.Page).html"
    }
    foreach ($member in $zip.Entries) {
        if ($member.Name -notmatch '\.(gltf|glb)$') { continue }
        $folder = $member.FullName.Substring(0, $member.FullName.LastIndexOf('/'))
        if (!$Pack.Folders.ContainsKey($folder)) { continue }
        $prefix, $kind, $category, $tags = $Pack.Folders[$folder]
        $stem = [IO.Path]::GetFileNameWithoutExtension($member.Name)
        $id = ($prefix + '_' + $stem.ToLowerInvariant()) -replace '[^a-z0-9_]+','_'
        if ($Only.Count -and $id -notin $Only) { continue }
        $doc = Read-GltfJson $member
        $name = ($stem -creplace '([a-z])([A-Z])','$1 $2') -replace '_',' ' -replace ' RM$',' (Root Motion)'
        if ($prefix -eq 'q_head') { $name += ' (Rigged)' }
        $item = @{ Id = $id; Kind = $kind; Category = $category }
        $words = ($name -replace '[()]','') -split '\s+'
        $entry = New-Entry $item $name @($author) $provider $url ($tags.Split(' ') + $words) $null
        if ($kind -eq 'animation') {
            $entry.clips = @($doc.animations.name)
            if (!$entry.clips.Count) { throw "No clips in $id" }
        }
        $members = [ordered]@{}
        $model = "models/$id/$($member.Name)"
        $members[$model] = $member.FullName
        $textures = @()
        foreach ($group in 'buffers','images') {
            foreach ($ref in $doc[$group]) {
                $uri = $ref['uri']
                if (!$uri -or $uri.StartsWith('data:')) { continue }
                $file = [uri]::UnescapeDataString($uri)
                Assert-ArchiveMember $file
                # Base Characters references two normal maps with an extra _png suffix.
                $source = if ($file -in 'T_Eye_Normal_png.png','T_Hair_1_Normal_png.png') {
                    $file.Replace('_png.png','.png')
                } else { $file }
                $members["models/$id/$file"] = "$folder/$source"
                if ($group -eq 'images') { $textures += "models/$id/$file" }
            }
        }
        $entry.archive = [ordered]@{ name = $Pack.Zip; sha256 = $Pack.Hash; members = $members }
        $stage = Join-Path ([IO.Path]::GetTempPath()) "framework-pack-$([guid]::NewGuid())"
        try {
            Copy-PackMembers $entry $stage
            $entry.sha256 = [ordered]@{}
            $bytes = 0L
            foreach ($path in $members.Keys) {
                $file = Join-Path $stage $path
                $entry.sha256[$path] = (Get-FileHash -LiteralPath $file).Hash
                $bytes += [IO.FileInfo]::new($file).Length
                $target = Join-Path $Root $path
                [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target))
                [IO.File]::Copy($file, $target, $true)
            }
            $entry.files['1k'] = [ordered]@{ model = $model; textures = $textures; bytes = $bytes }
            $preview = "thumbs/$id.png"
            if (Test-Path -LiteralPath (Join-Path $Root $preview)) {
                $entry.preview = $preview
                $entry.sha256[$preview] = (Get-FileHash -LiteralPath (Join-Path $Root $preview)).Hash
            }
            $entry
        } finally {
            if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
        }
    }
}

function Restore-Entry($Entry, [string]$Directory) {
    $id = $Entry.id
    if ($id -notmatch '^[A-Za-z0-9_-]+$' -or !$Entry.sha256.Count) { throw "Invalid manifest entry $id" }
    $missing = @(
        foreach ($pair in $Entry.sha256.GetEnumerator()) {
            Assert-RelativePath $pair.Key
            $path = Join-Path $Directory $pair.Key
            if (!(Test-Path -LiteralPath $path -PathType Leaf) -or
                (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $pair.Value) {
                $pair.Key
            }
        }
    )
    if (!$missing.Count) { return }
    if ($VerifyOnly) { throw "Missing or corrupt files for $id ($($missing -join ', '))" }

    # Stage one complete asset. A provider changing its inventory cannot
    # overwrite the installed catalog or install unlisted files.
    $Root = Join-Path ([IO.Path]::GetTempPath()) "framework3d-restore-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Path $Root | Out-Null
    try {
        $item = @{
            Id = $id; Kind = $Entry.kind; Category = $Entry.category
            Hero = $Entry.files.Contains('2k')
            KeepDirectXNormal = $Entry.sha256.Keys -like '*_NormalDX.jpg'
        }
        if ($Entry.Contains('archive')) {
            Copy-PackMembers $Entry $Root
            if ($Entry.preview -in $missing) {
                Assert-ArchiveMember $Entry.preview
                [void][IO.Directory]::CreateDirectory((Join-Path $Root 'thumbs'))
                [IO.File]::Copy((Join-Path $catalogRoot $Entry.preview), (Join-Path $Root $Entry.preview))
            }
        } else {
            switch ($Entry.provider) {
                'Poly Haven' { $null = Add-PolyHavenAsset $item }
                'ambientCG' { $null = Add-AmbientCgAsset $item }
                default { throw "Unsupported provider for $id" }
            }
        }
        foreach ($relative in $missing) {
            $file = Join-Path $Root $relative
            if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Entry.sha256[$relative]) {
                throw "SHA-256 mismatch for $relative"
            }
            $target = Join-Path $Directory $relative
            New-Item -ItemType Directory -Force -Path (Split-Path $target -Parent) | Out-Null
            Copy-Item -LiteralPath $file -Destination $target -Force
        }
    } finally {
        Remove-Item -LiteralPath $Root -Recurse -Force
    }
}

# Sun estimation for HDRIs. Decodes a Radiance .hdr (RGBE, flat or new-style
# RLE), finds the brightest texel above the horizon and measures the share of
# the panorama's light (solid-angle weighted) within 4 degrees of it. When that
# share is at least 15 % the texel is reported as the sun. The direction uses
# the engine's panorama mapping at environment_rotation 0 (scene.wgsl:
# u = atan2(z, x) / 2pi + 0.5, v = acos(y) / pi), Y up, pointing towards the sun.
# Returns [x, y, z, elevation_deg, azimuth_deg, energy_fraction] or $null.
# ---------------------------------------------------------------------------
if (-not ('Framework3D.SunEstimator' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
namespace Framework3D {
public static class SunEstimator {
    static string ReadLine(Stream s) {
        var b = new StringBuilder();
        int c;
        while ((c = s.ReadByte()) >= 0 && c != '\n') { b.Append((char)c); if (b.Length > 4096) throw new InvalidDataException("header line too long"); }
        if (c < 0 && b.Length == 0) throw new EndOfStreamException();
        return b.ToString();
    }
    static int Next(Stream s) { int c = s.ReadByte(); if (c < 0) throw new EndOfStreamException(); return c; }
    public static double[] Estimate(string path) {
        using var s = new BufferedStream(File.OpenRead(path), 1 << 16);
        if (!ReadLine(s).StartsWith("#?")) throw new InvalidDataException("not a Radiance file: " + path);
        while (ReadLine(s).Length > 0) { }
        var dims = ReadLine(s).Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (dims.Length != 4 || dims[0] != "-Y" || dims[2] != "+X") throw new InvalidDataException("unsupported orientation in " + path);
        int h = int.Parse(dims[1]), w = int.Parse(dims[3]);
        if (w <= 0 || h <= 0 || (long)w * h > 64L << 20) throw new InvalidDataException("bad size in " + path);
        var lum = new float[(long)w * h];
        var line = new byte[w * 4];
        for (int y = 0; y < h; y++) {
            int a = Next(s), b = Next(s), c = Next(s), d = Next(s);
            if (a == 2 && b == 2 && ((c << 8) | d) == w && w >= 8 && w < 32768) {
                for (int ch = 0; ch < 4; ch++) {
                    int x = 0;
                    while (x < w) {
                        int n = Next(s);
                        if (n > 128) { n -= 128; int v = Next(s); if (x + n > w) throw new InvalidDataException("bad run"); for (int i = 0; i < n; i++) line[(x++) * 4 + ch] = (byte)v; }
                        else { if (n == 0 || x + n > w) throw new InvalidDataException("bad literal"); for (int i = 0; i < n; i++) line[(x++) * 4 + ch] = (byte)Next(s); }
                    }
                }
            } else {
                line[0] = (byte)a; line[1] = (byte)b; line[2] = (byte)c; line[3] = (byte)d;
                for (int i = 4; i < w * 4; i++) line[i] = (byte)Next(s);
            }
            for (int x = 0; x < w; x++) {
                int e = line[x * 4 + 3];
                if (e == 0) continue;
                double f = Math.Pow(2.0, e - 136);
                lum[(long)y * w + x] = (float)((0.2126 * line[x * 4] + 0.7152 * line[x * 4 + 1] + 0.0722 * line[x * 4 + 2]) * f);
            }
        }
        long best = -1; float peak = 0;
        for (int y = 0; y < h / 2; y++) for (int x = 0; x < w; x++) { long i = (long)y * w + x; if (lum[i] > peak) { peak = lum[i]; best = i; } }
        if (best < 0) return null;
        Func<int, int, double[]> dir = (px, py) => {
            double theta = ((px + 0.5) / w - 0.5) * 2 * Math.PI, phi = (py + 0.5) / h * Math.PI;
            return new[] { Math.Sin(phi) * Math.Cos(theta), Math.Cos(phi), Math.Sin(phi) * Math.Sin(theta) };
        };
        var sun = dir((int)(best % w), (int)(best / w));
        double cap = Math.Cos(4.0 * Math.PI / 180), total = 0, inside = 0;
        for (int y = 0; y < h; y++) {
            double weight = Math.Sin((y + 0.5) / h * Math.PI);
            for (int x = 0; x < w; x++) {
                double e = lum[(long)y * w + x] * weight;
                if (e <= 0) continue;
                total += e;
                var v = dir(x, y);
                if (v[0] * sun[0] + v[1] * sun[1] + v[2] * sun[2] >= cap) inside += e;
            }
        }
        double fraction = total > 0 ? inside / total : 0;
        if (fraction < 0.15) return null;
        double elevation = Math.Asin(Math.Clamp(sun[1], -1, 1)) * 180 / Math.PI;
        double azimuth = Math.Atan2(sun[2], sun[0]) * 180 / Math.PI;
        return new[] { sun[0], sun[1], sun[2], elevation, azimuth, fraction };
    }
}
}
'@
}

# ---------------------------------------------------------------------------
# Dot-source to test the member guard without touching the catalog.
if ($MyInvocation.InvocationName -eq '.') { return }
if ($WebOnly -and ($LocalOnly -or $Refresh)) { throw '-WebOnly is for restore or verification' }
try {
$catalogRoot = Join-Path (Split-Path $PSScriptRoot -Parent) 'assets/library'
if ($VerifyOnly -and $Refresh) { throw 'Choose either -VerifyOnly or -Refresh' }
if (!$Refresh) {
    if ($Prune) { throw '-Prune requires -Refresh' }
    $catalog = Join-Path $catalogRoot 'library.json'
    $manifest = Get-Content -LiteralPath $catalog -Raw | ConvertFrom-Json -AsHashtable
    if ($WebOnly) { $manifest.assets = @($manifest.assets | Where-Object { !$_.Contains('archive') }) }
    if ($LocalOnly) { $manifest.assets = @($manifest.assets | Where-Object { $_.Contains('archive') }) }
    $selected = @($manifest.assets | Where-Object { !$Only.Count -or $_.id -in $Only })
    if ($Only.Count -and $selected.Count -ne $Only.Count) { throw 'Unknown or duplicate library ID' }
    $count = 0
    foreach ($entry in $selected) {
        Restore-Entry $entry $Root
        $count += $entry.sha256.Count
    }
    Write-Host "Verified $count files for $($selected.Count) assets (SHA-256)."
    return
}

# Main
# ---------------------------------------------------------------------------
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$Root = (Resolve-Path -LiteralPath $Root).Path
$ids = @{}
foreach ($item in $Curated) {
    if ($ids.ContainsKey($item.Id.ToLowerInvariant())) { throw "Duplicate curated id '$($item.Id)'" }
    $ids[$item.Id.ToLowerInvariant()] = $true
}

$selected = @($Curated | Where-Object { !$LocalOnly -and (!$Only.Count -or $_.Id -in $Only) })
$entries = [Collections.Generic.List[object]]::new()
if ($LocalOnly -and !$Only.Count) {
    $base = Get-Content -LiteralPath (Join-Path $catalogRoot 'library.json') -Raw | ConvertFrom-Json -AsHashtable
    foreach ($entry in $base.assets) { if (!$entry.Contains('archive')) { $entries.Add($entry) } }
}
if (!$Only.Count -or $Only.Where({ !$ids.ContainsKey($_) }).Count) {
    foreach ($pack in $packs) {
        if ($Only.Count -and !$Only.Where({ !$ids.ContainsKey($_) }).Count) { break }
        foreach ($entry in (Get-PackEntries $pack)) {
            if ($ids.ContainsKey($entry.id)) { throw "Duplicate id $($entry.id)" }
            $ids[$entry.id] = $true
            $entries.Add($entry)
        }
    }
}
if ($Only.Count -gt 0 -and $selected.Count + $entries.Count -ne $Only.Count) {
    throw "Some -Only IDs are not in the curated list: $($Only -join ', ')"
}
$failures = [Collections.Generic.List[string]]::new()
$index = 0
foreach ($item in $selected) {
    $index += 1
    Write-Host ("[{0}/{1}] {2} {3} ({4})" -f $index, $selected.Count, $item.Kind, $item.Id, $item.Source)
    try {
        $entry = switch ($item.Source) {
            'polyhaven' { Add-PolyHavenAsset $item }
            'ambientcg' { Add-AmbientCgAsset $item }
            default { throw "Unknown source '$($item.Source)'" }
        }
        $entry.sha256 = Get-EntryHashes $entry $Root
        $entries.Add($entry)
    }
    catch {
        # One unavailable asset must not abort the whole library; it is left out
        # of the manifest and listed at the end.
        Write-Warning "Skipped $($item.Id): $($_.Exception.Message)"
        $failures.Add("$($item.Id): $($_.Exception.Message)")
    }
}
if ($failures.Count) { throw "Catalog unchanged. Failed assets: $($failures -join ', ')" }
if ($Only.Count -gt 0) {
    $entries | ConvertTo-Json -Depth 16 | Write-Host
    Write-Host 'Partial run: library.json was not rewritten.'
    return
}

$kindOrder = @{ material = 0; model = 1; hdri = 2; character = 3; animation = 4 }
$sorted = $entries | Sort-Object { $_.Contains('archive') }, { $kindOrder[$_.kind] }, { $_.category }, { $_.id }
$manifest = [ordered]@{
    format    = 'framework3d-library'
    version   = 1
    generated = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd\THH:mm:ss\Z')
    generator = 'tools/fetch_library.ps1'
    assets    = @($sorted)
}
$json = $manifest | ConvertTo-Json -Depth 16
[IO.File]::WriteAllText((Join-Path $Root 'library.json'), $json.Replace("`r`n", "`n") + "`n", [Text.UTF8Encoding]::new($false))

# ATTRIBUTION.md is generated from the same data so it never drifts from the manifest.
$lines = [Collections.Generic.List[string]]::new()
$lines.Add('# Framework Asset Library attribution')
$lines.Add('')
$lines.Add("Every asset in this library is dedicated to the public domain under [CC0 1.0 Universal]($LicenseUrl). Attribution is not required; the authors and sources below are recorded so that credit can be given and provenance checked.")
$lines.Add('')
$lines.Add('- [Poly Haven](https://polyhaven.com) assets: [Poly Haven license](https://polyhaven.com/license). Fetched with the Poly Haven public API (Powered by Poly Haven).')
$lines.Add('- [ambientCG](https://ambientcg.com) assets: [ambientCG license](https://docs.ambientcg.com/license/). ambientCG asks for, but does not require, the credit "Created using <asset> from ambientCG.com, licensed under the Creative Commons CC0 1.0 Universal License." Its API does not list individual authors, so those assets are credited to ambientCG.')
$lines.Add('')
foreach ($kind in 'material', 'model', 'hdri', 'character', 'animation') {
    $title = @{ material = 'Materials'; model = 'Models'; hdri = 'HDR environments'; character = 'Characters'; animation = 'Animation libraries' }[$kind]
    $group = @($sorted | Where-Object { $_.kind -eq $kind })
    $lines.Add("## $title ($($group.Count))")
    $lines.Add('')
    $lines.Add('| Asset | ID | Category | Authors | Source | License |')
    $lines.Add('|---|---|---|---|---|---|')
    foreach ($entry in $group) {
        $authors = ($entry.authors -join ', ') -replace '\|', '\|'
        $lines.Add("| $($entry.name) | ``$($entry.id)`` | $($entry.category) | $authors | [$($entry.provider)]($($entry.source_url)) | CC0 1.0 |")
    }
    $lines.Add('')
}
[IO.File]::WriteAllText((Join-Path $Root 'ATTRIBUTION.md'), ($lines -join "`n"), [Text.UTF8Encoding]::new($false))

# Report and optionally prune files the manifest no longer references.
$referenced = @{}
foreach ($entry in $sorted) {
    if ($entry.preview) { $referenced[$entry.preview] = $true }
    foreach ($tier in $entry.files.Values) {
        foreach ($key in 'model', 'hdri') { if ($tier.Contains($key)) { $referenced[$tier[$key]] = $true } }
        if ($tier.Contains('maps')) { foreach ($path in $tier.maps.Values) { $referenced[$path] = $true } }
        if ($tier.Contains('textures')) { foreach ($path in $tier.textures) { $referenced[$path] = $true } }
    }
}
$known = @('library.json', 'ATTRIBUTION.md', 'README.md')
$unreferenced = Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object {
    $relative = [IO.Path]::GetRelativePath($Root, $_.FullName) -replace '\\', '/'
    -not $referenced.ContainsKey($relative) -and $relative -notin $known -and $relative -notlike '*.bin'
}
foreach ($file in $unreferenced) {
    if ($Prune) { Remove-Item -LiteralPath $file.FullName -Force; Write-Host "  pruned $($file.FullName)" }
    else { Write-Warning "Unreferenced file: $($file.FullName)" }
}

$all = Get-ChildItem -LiteralPath $Root -Recurse -File
$total = ($all | Measure-Object Length -Sum).Sum
foreach ($kind in 'material', 'model', 'hdri', 'character', 'animation') {
    Write-Host ("{0,-9} {1,3}" -f $kind, @($sorted | Where-Object { $_.kind -eq $kind }).Count)
}
Write-Host ("Library: {0} files, {1:N1} MiB in {2}" -f $all.Count, ($total / 1MB), $Root)
if ($failures.Count -gt 0) {
    Write-Warning "$($failures.Count) curated assets were skipped:`n  $($failures -join "`n  ")"
    exit 1
}
} finally {
    foreach ($pack in $opened.Values) { $pack.Zip.Dispose() }
}
