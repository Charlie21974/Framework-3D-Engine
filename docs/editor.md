# Editor

Open panels from **Window**. Drag tabs to rearrange the workspace and drag dividers to resize panels.

| Panel | Use |
| --- | --- |
| Outliner | Browse the entity hierarchy, select and rename objects, and organize them by parent. |
| Viewport | Select objects in the scene, navigate the camera and edit transforms with gizmos. |
| Inspector | Edit selected entities, transforms, materials and components. |
| Content Browser | Browse imported models and place them in the scene. The [Library](asset-library.md) tab also offers materials and environments. |
| Console | Read editor and runtime messages. |
| Profiler | Inspect frame history and [GPU pass timings](rendering.md). |
| History | Click an entry to undo or redo to that point. |
| Project Settings | Set graphics quality, overrides and resolution. Reset to Defaults restores High and fixed resolution. |
| Audio Mixer | Mix buses and preview clips. See [Audio](audio.md). |
| AI Operations | Inspect agent activity. See [Agent tools](ai/getting-started.md). |
| Script Editor | Edit project scripts and inline source. See [Scripting](scripting.md). |
| Sky | Set physical atmosphere, solar time, clouds and fog. See [Sky](sky.md). |

## Layouts

**Window → Layouts** offers Default, Level Design, Lighting and Scripting. Default puts the Outliner on the left, the Inspector group on the right, and the Content Browser group below the Viewport. Level Design gives History its own pane and includes Terrain when registered. Lighting includes Sky. Scripting includes Script Editor.

Enter a name in **Layout name** and click **Save** to keep a copy. Use the **Saved** list to load or delete named layouts. The current workspace and named layouts live in `<config>/Framework3D/layouts.json`. Set `FRAMEWORK3D_CONFIG_DIR` to override the directory. Use `--layout NAME` to start with a preset for one run.

## Editing and play

Use **Edit → Undo** and **Redo** to step through edit commands. The toolbar's Play control starts simulation from the edit scene. Pause holds the current runtime state, Play resumes it, and Stop restores the edit scene.

| Action | Shortcut |
| --- | --- |
| New, open, save | Ctrl/Cmd+N, Ctrl/Cmd+O, Ctrl/Cmd+S |
| Save As | Ctrl/Cmd+Shift+S |
| Undo / redo | Ctrl/Cmd+Z / Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y |
| Duplicate / delete | Ctrl/Cmd+D / Delete |
| Rename in Outliner | F2 |
| Start or stop Play mode | Ctrl/Cmd+P |
| Move / Rotate / Scale | W / E / R |
| Cancel an active gizmo drag | Esc |
| Frame selection / reset view | F / Home |
| Orbit / pan / zoom | Right-drag / middle-drag / mouse wheel |

Move uses world axes. Rotate and Scale use local axes.

See the [editor](../src/editor.rs), [workspace](../src/ui/workspace.rs) and [input routing](../src/main.rs).
