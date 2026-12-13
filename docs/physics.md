# Physics

Select an entity and use **Add Component** in the Inspector.

| Component | Purpose |
| --- | --- |
| Rigid body (`rigidbody`) | Dynamic bodies fall and collide. Kinematic bodies follow their transforms and push dynamic bodies. Fixed bodies stay in place. |
| Collider (`collider`) | Box, sphere, capsule, mesh or convex hull. Attaches to the nearest rigid body on the entity or an ancestor. Without a body, it forms fixed geometry. A sensor reports triggers. Layers and masks control collision pairs. |
| Joint (`joint`) | Connects bodies with a fixed, hinge, slider or ball joint. Target 0 anchors the joint to the world. Hinges and sliders support motors. |
| Character controller (`character_controller`) | Player capsule with first- or third-person camera. Use WASD to move, Shift to sprint, Space to jump and right-drag or arrow keys to look. |

Play builds a Rapier world from the scene. Physics accumulates elapsed time and advances in fixed 1/60-second steps, with up to eight steps per update. It interpolates simulated poses when writing transforms back to the scene. Changes to physics components during play rebuild the world. Stop restores the edit scene.

## Character movement and camera

Place the capsule centre half the **Height** above the ground. The first controller receives input. It accelerates and brakes on the ground, steers more slowly in the air and follows descending steps. Space works for about 100 ms after leaving an edge or 120 ms before landing. **Slope limit** and **Step height** govern climbing.

In third person the body turns toward movement independently of the view. Scroll to zoom. **Shoulder offset** moves the camera right in metres, or left for negative values. The camera follows smoothly, pulls in against solid colliders and eases back out. First person uses the eye position directly.

Scenes with a character use the terrain heightfield as solid ground. Give rocks and other obstacles solid colliders. **Bush speed ×** scales walking and sprinting near terrain, from normal speed on clear ground to 60% by default at 0.06 bushes per square metre. Set it to 1 to disable slowdown. The controller samples the combined Bush placement masks, including painted exclusions. Individual GPU instances and graphics quality settings do not affect movement.

Run `framework3d --demo --physics-demo --play` to see crates, balls and capsules fall onto Pinewatch colliders beside a motor-driven hinge.

See [component definitions](../src/physics/components.rs), the [simulation step](../src/physics/world.rs) and the [demo setup](../src/physics/demo.rs).
