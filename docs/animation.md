# Animation

Add an **Animator** component to an entity. Its model is a `.glb` or `.gltf` file. Set a starting clip and playback speed in the Inspector. The component also stores a controller definition and initial parameter values.

Clips sample keyframed joint translation, rotation and scale. The glTF loader treats scene nodes as joints, so rigid attachments can follow animated nodes too. Optional `<stem>.markers.json` sidecars add named clip events.

A controller defines layers, states and transitions. Each layer has a default state. A state can play a clip or use a 1D or 2D blend space. Transitions can use parameter conditions and exit times, and crossfade over a duration. Additional layers can override or add to the first layer with joint masks. Root motion and events come from the first layer. See the [controller source and JSON example](../src/animation/controller.rs).

During Play, the engine evaluates poses and uses CPU linear blend skinning to produce vertices for the renderer. The bundled default model is [RobotExpressive](../assets/characters/quaternius-robot/RobotExpressive.glb), a CC0 1.0 model by Tomás Laulhé with modifications by Don McCurdy. The animation loader preserves base color factors and skips textures and morph targets, including the robot's facial expressions.

See the [robot attribution](../assets/characters/quaternius-robot/README.md), [Animator](../src/animation/system.rs), [glTF loader](../src/animation/gltf.rs) and [CPU skinning](../src/animation/skinning.rs).
