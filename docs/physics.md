# Physics

Select an entity and use **Add Component** in the Inspector.

| Component | Purpose |
| --- | --- |
| Rigid body (`rigidbody`) | Dynamic bodies fall and collide. Kinematic bodies follow their transforms and push dynamic bodies. Fixed bodies stay in place. |
| Collider (`collider`) | Box, sphere, capsule, mesh or convex hull. Attaches to the nearest rigid body on the entity or an ancestor. Without a body, it forms fixed geometry. A sensor reports triggers. Layers and masks control collision pairs. |
| Joint (`joint`) | Connects bodies with a fixed, hinge, slider or ball joint. Target 0 anchors the joint to the world. Hinges and sliders support motors. |
| Character controller (`character_controller`) | Player capsule with first- or third-person camera. Use WASD to move, Shift to sprint, Space to jump and right-drag or arrow keys to look. |

Play builds a Rapier world from the scene. Physics accumulates elapsed time and advances in fixed 1/60-second steps, with up to eight steps per update. It interpolates simulated poses when writing transforms back to the scene. Changes to physics components during play rebuild the world. Stop restores the edit scene.

Run `framework3d --demo --physics-demo --play` to see crates, balls and capsules fall onto Pinewatch colliders beside a motor-driven hinge.

See [component definitions](../src/physics/components.rs), the [simulation step](../src/physics/world.rs) and the [demo setup](../src/physics/demo.rs).
