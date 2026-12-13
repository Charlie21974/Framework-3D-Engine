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

## Automatic inspector

Components without a dedicated editor, and settings such as Wind, get a panel built from their data. Numbers become drag fields or sliders, true/false values become checkboxes, text becomes text fields, three or four numbers become X/Y/Z(/W) rows (or a colour picker when the field is named like a colour), nested objects become collapsible sections, and lists have Add item, move up/down and remove buttons. A **Reset** button restores a field's default when one is known. Inspectors with eight or more top-level fields get a filter box.

Every change creates an undo step like any other Inspector edit; continuous drags merge into one. Components with no dedicated editor also have a **Raw JSON** toggle. Invalid JSON is flagged and not applied.

Developers: `ui::inspect::register_schema(name, Schema)` adds labels, tooltips, ranges, units, enum options and colour hints. `value_editor` edits a `serde_json::Value`, and `serde_editor` edits any serde type that implements `Default`.

## Command palette

Press **Ctrl/Cmd+Shift+P** or **F1** (or choose **Help → Command Palette**) to search every editor action: file, edit, create, tools, view, play, panels and layouts. Type to filter. The match is fuzzy, so `dup` finds Duplicate and `sa as` finds Save Scene As. Use Up and Down to move, **Enter** to run and **Esc** to close. Each row shows its shortcut. A command that cannot run now is dimmed and shows the reason, for example "Select an object first".

## Keyboard shortcuts

Menus, the palette and the keyboard share one command list, so the shortcuts below are defaults you can change. Open **Help → Keyboard Shortcuts** (or search the palette for it) to view and search them. **Set** replaces a command's bindings, **Add** keeps the existing ones, **Clear** unbinds it and **Reset** restores its default. If a key is already used, the window names the other command and asks whether to reassign it. **Reset All to Defaults** restores everything.

Changes are saved to `<config>/Framework3D/keybindings.json` next to `layouts.json`, and `FRAMEWORK3D_CONFIG_DIR` overrides the directory. The file lists only the commands you changed, for example `{"version": 1, "bindings": {"edit.group": ["Ctrl+G"]}}`. An unreadable file is ignored with a console warning. Plain keys such as W, F and Delete do not fire while a text field has focus, and file shortcuts and the palette still do.

## Viewport camera

Drag with the right mouse button to look around: the camera turns in place and does not orbit a pivot. Drag with the middle button to pan, and scroll to move toward or away from the point in the centre of the view. Hold the right button and press **W A S D** to fly, with **Q** and **E** to sink and rise. Hold **Shift** to fly four times faster. While flying, the wheel sets the fly speed (0.5 to 500 m/s, starting at 8 m/s) instead of zooming. Shortcuts stay quiet while the right button is held over the viewport, so W and E do not switch gizmo modes. Flying is off in Play mode, where the character owns WASD.

## Graphics settings

The **Graphics** menu and Project Settings share one set of collapsible sections: Preset, Upscaling, Anti-aliasing, Shadows, Ambient occlusion, Effects, Performance (dynamic resolution, render scale, culling, LOD) and Display (VSync and the performance overlay). Hover a control for its cost or benefit. Changing any individual setting marks the preset as Custom. Under **Upscaling**, a line such as "1280 × 720 → 1920 × 1080" shows the render size and the viewport size it is reconstructed to.

## Performance overlay

A semi-transparent overlay in the top-left of the viewport. **Minimal** shows FPS and frame time. **Detailed** adds GPU time, average and 95th/99th percentile frame times over the last 240 frames, a frame-time graph with 16.7 ms and 33.3 ms guide lines, the render and viewport resolution with the upscaler mode, and the four slowest GPU passes. Choose **Off**, **Minimal** or **Detailed** in Graphics → Display. The choice is saved to `<config>/Framework3D/overlay.json`.

## VSync

The **Display** section has a **VSync** checkbox. Turn it off to present frames as soon as they are ready, which raises the frame rate but may tear. The windowing backend fixes VSync when the window is created, so the change applies on the next start and the panel says so until then. The choice is saved to `<config>/Framework3D/preferences.json`. Benchmarks always run without VSync.

## Look and accessibility

The editor uses one fixed dark theme. The Outliner rows and the 3D viewport carry labels for assistive technology. There are no settings yet for theme, contrast or interface size.

## Editing and play

Use **Edit → Undo** and **Redo** to step through edit commands. The toolbar's Play control starts simulation from the edit scene. Pause holds the current runtime state, Play resumes it, and Stop restores the edit scene.

| Action | Shortcut |
| --- | --- |
| New, open, save | Ctrl/Cmd+N, Ctrl/Cmd+O, Ctrl/Cmd+S |
| Save As | Ctrl/Cmd+Shift+S |
| Undo / redo | Ctrl/Cmd+Z / Ctrl/Cmd+Y or Ctrl/Cmd+Shift+Z |
| Duplicate / delete | Ctrl/Cmd+D / Delete |
| Rename the selection | F2 |
| Command palette | Ctrl/Cmd+Shift+P or F1 |
| Start or stop Play mode | Ctrl/Cmd+P |
| Move / Rotate / Scale | W / E / R |
| Cancel an active gizmo drag | Esc |
| Frame selection / reset view | F / Home |
| Orbit / pan / zoom | Right-drag / middle-drag / mouse wheel |

Move uses world axes. Rotate and Scale use local axes. These are the defaults; see [Keyboard shortcuts](#keyboard-shortcuts) to rebind them.

### Play mode

While the simulation runs or is paused, the viewport gets a tinted frame and a badge. Commands that change the scene structure are disabled with the tooltip "Stop play mode to change the scene structure": Undo, Redo, Rename, Duplicate, Delete, Group, Move to Root and Create in the Edit menu, the Outliner context menus and the palette, plus dragging to reparent and the visibility and lock toggles. The gizmo tool keys (W, E, R) belong to gameplay and do nothing while playing. Stop restores the edited scene and re-enables them.

See the [editor](../src/editor.rs), [workspace](../src/ui/workspace.rs) and [input routing](../src/main.rs).
