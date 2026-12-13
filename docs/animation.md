# Animation

Add an **Animator** component to an entity. Its model is a `.glb` or `.gltf` file. Set a starting clip and playback speed in the Inspector. The component also stores a controller definition and initial parameter values.

Clips sample keyframed joint translation, rotation and scale. The glTF loader treats scene nodes as joints, so rigid attachments can follow animated nodes too. Optional `<stem>.markers.json` sidecars add named clip events.

A controller defines layers, states and transitions. Each layer has a default state. A state can play a clip or use a 1D or 2D blend space. Transitions can use parameter conditions and exit times, and crossfade over a duration. Additional layers can override or add to the first layer with joint masks. Root motion and events come from the first layer. See the [controller source and JSON example](../src/animation/controller.rs).

During Play, the engine evaluates poses and uses CPU linear blend skinning to produce vertices for the renderer. The bundled default model is [RobotExpressive](../assets/characters/quaternius-robot/RobotExpressive.glb), a CC0 1.0 model by Tomás Laulhé with modifications by Don McCurdy. The animation loader preserves base color factors and skips textures and morph targets, including the robot's facial expressions.

See the [robot attribution](../assets/characters/quaternius-robot/README.md), [Animator](../src/animation/system.rs), [glTF loader](../src/animation/gltf.rs) and [CPU skinning](../src/animation/skinning.rs).

## External animation libraries

Put an ordered `libraries` array in the scene's Animator component. For example, with the Quaternius Universal Base Characters and Universal Animation Library 1 files together, use the following component data.

```json
{
  "model": "Superhero_Male_FullBody.gltf",
  "libraries": ["UAL1_Standard.glb"]
}
```

The female model works with the same library. Import the character mesh into the scene and keep its external buffers and textures available. Check texture filenames against the glTF image URIs if importing fails. Some pack layouts use `_Normal.png` on disk where the glTF refers to `_Normal_png.png`.

Absolute paths work directly. Relative paths search the host's project folder when supplied, then the model's folder for libraries, then the working folder, engine folder and installed Asset Library. The scene stores references, so ship the animation files with the project. Set `clip` to an external clip name for manual playback or use it in a controller state. Embedded clips win name collisions, followed by earlier libraries. Libraries are parsed once per Play session and only contribute motion data and markers.

Retargeting matches joint names ignoring case and namespace prefixes such as `mixamorig:`. Local rotations transfer relative to each rig's rest pose. Only root, hips and pelvis translation deltas transfer, scaled by the ratio of rest hip heights (1 if unavailable). Limb lengths and scales stay with the character. Unmatched joints keep their rest pose. Use compatible joint axes, hierarchy and units. This mapping cannot infer arbitrary bone renames or repair differing bone axes.

## Controller-driven humanoids

The host must call `Animation::update_with_characters` after physics writes the interpolated transforms. The standalone animation system has no physics input and continues to play its normal controller. The two callbacks supply [movement data](../src/animation/locomotion.rs) by entity ID and a ground sample under each animated ankle. Use the character anchor minus half the capsule height for `feet_offset`. Ground queries should return world Y and the surface normal, excluding sensors and the character itself.

1. Import a skinned humanoid glTF with **in-place** clips embedded or supplied through `libraries`. Use Y up, positive uniform scale, and matching footfall phases across gaits. The controller faces local −Z. When both foot-to-toe directions clearly point toward +Z at rest, as on the Superhero rigs, automatic locomotion turns the pose 180° before IK.
2. On the placed model root add **Character Controller** and **Animator**. Set Animator's model to that glTF, leave the starting clip empty and speed at 1, and use no controller layers or root motion. Use third-person mode to see the result. A successful scripted PlayAnimation request takes over until Play restarts.
3. Default matching ignores case and searches clip names for idle, walk, run (also jog or sprint), jump and fall. Idle and one moving gait are required. If a gait is missing the other covers both speeds. One air clip covers both directions, and without either air clip the ground blend continues. Jump and fall sample a shared clock from takeoff and hold their final frame.

Optional fields in the scene's `animator` component can override ambiguous matches. Omitted fields use defaults. Explicit names match complete names ignoring case.

```json
{
  "locomotion": {
    "enabled": true,
    "idle": "Idle",
    "walk": "Walk",
    "run": "Sprint",
    "jump": "Jump",
    "fall": "Fall",
    "walk_stride": 1.3,
    "run_stride": 5.5,
    "ik": true,
    "pelvis": "Hips",
    "left": { "thigh": "LeftUpperLeg", "calf": "LeftLowerLeg", "foot": "LeftFoot" },
    "right": { "thigh": "RightUpperLeg", "calf": "RightLowerLeg", "foot": "RightFoot" }
  }
}
```

Stride is the distance in world metres per **full loop** (typically two steps). A larger stride slows the cycle at a given speed. The blend reaches full walk at 40% of controller speed and mixes toward run between walk and sprint speed. Physics owns displacement.

For UAL1 Standard, automatic selection uses `Idle_Loop`, `Walk_Loop`, `Sprint_Loop`, `Jump_Start` and `Jump_Loop` (descent). The default strides come from measuring the root displacement of the matching `UAL1_Standard_RM.glb` cycles. Use the in-place version for controller playback. To substitute jogging, set `run` to `Jog_Fwd_Loop` and `run_stride` to 5.0.

IK detects Left/Right or L/R prefixes and suffixes, including `Thigh.L`, `Calf.L`, `Foot.L` and Mixamo's `mixamorig:LeftUpLeg`, `LeftLeg`, `LeftFoot`. The common ancestor of both thighs is the default pelvis. If either chain is missing, gait animation still works. Two short ground probes adjust the authored ankle heights while preserving swing lift. Corrections fade in air and on missed hits. Height adjustments are limited to ±0.4 m and foot tilt to 25°. Set `ik` false for gait only or `enabled` false to keep normal Animator playback.

## Animation panel

Open **Window → Panels → Animation** and select a character (clicking any of its mesh parts works; the panel uses the nearest entity with an Animator). Without an Animator the panel offers **Add Animator component**.

- **Clips** lists embedded and library clips with their source and duration, with a search box. Selecting a clip previews it on the character in the viewport, with Play/Pause, Loop, a speed field, a scrub bar and a time and frame readout (30 fps display). Preview only replaces the rendered skin. It never edits entity transforms, and it records no undo step. The bind pose returns when you deselect, change selection, close the panel or start Play.
- **Locomotion** shows the clip each slot (idle, walk, run, jump, fall) resolves to. Pick a clip in a dropdown to write an explicit name into the component (undoable), or choose Auto. Walk and run stride fields, an **Add animation library…** picker (.glb or .gltf, stored relative to the project folder when inside it) and a list of linked libraries with Remove buttons edit the same component.
- **Model facing** sets which way the model's rest pose faces. Auto detects it from the toes. If the character looks backwards while walking forward, pick **Faces backward (turn 180°)**, or **Faces forward** if Auto turned it the wrong way. This writes `locomotion.facing` (`auto`, `forward` or `backward`).
- **Preview locomotion** drives the real locomotion blend with a speed slider (0 to the Character Controller's run speed, or the defaults 4 and 7.2 m/s) and Grounded, Jumping or Falling buttons. Bars show the smoothed blend weights. There is no physics in the editor, so ground probes see a flat floor at the entity's origin.
- **Foot IK** toggles the `ik` option and shows the detected thigh, calf and foot bones for each side and the pelvis, each with an override dropdown. The engine has no IK debug drawing, so the panel offers none.
