# Scripting

Add a **Script** component to an entity in the Inspector. Use a project-relative file path such as `scripts/door.rhai` or enter inline Rhai source. The project root is the saved scene's folder. For unsaved scenes it uses the engine's `assets` folder when found, with the working directory as fallback.

Scripts run in Play. Define any of `start()`, `update(dt)`, `on_event(event)`, `stop()` and `on_reload()`. The `this` map holds instance state, starts with component parameters and survives hot reload. `on_reload()` runs in place of `start()` on reload.

## Sandbox

File and inline sources are capped at 256 KiB. Imports resolve inside the project's `scripts` folder. For example, `import "easing" as easing;` loads `scripts/easing.rhai`. The engine disables `eval` and uses strict variables.

The default limits are 250,000 operations per call or top-level load, a 200 ms deadline checked during execution, 32 call levels, and expression depths of 64 outside functions and 32 inside functions. Strings are capped at 64 KiB, arrays and maps at 512 entries each, modules at 16, variables at 512 and functions at 256.

## Script API

| Area | Functions |
| --- | --- |
| Time and logging | `dt`, `time`, `log`, `warn` |
| Entities | `entity_id`, `exists`, `find`, `find_all`, `name`, `parent` |
| Transforms and appearance | `position`, `rotation`, `scale` and their `set_` forms, plus `world_position`, `visible`, `set_visible`, `color`, `set_color` |
| Components | `get_component`, `set_component`, `has_component` |
| Input | `key_held`, `key_pressed`, `axis`, `mouse_delta`, `mouse_button`, `scroll` |
| Events and requests | `emit`, `request` |
| Physics, audio and animation | `apply_impulse`, `set_velocity`, `teleport`, `play_sound`, `play_animation`, `set_animation_parameter` |
| Math | `vec3`, vector operators, `length`, `length_squared`, `normalize`, `dot`, `cross`, `distance`, `to_array`, `lerp`, `clamp` |

See the [API registrations](../src/scripting/api.rs) for signatures.

## Script Editor and examples

Open **Window → Script Editor** or use the Scripting layout. Browse, create, edit, save and revert project `.rhai` files. Select an entity with a Script component to edit its inline source. The editor offers syntax checks.

- [Door](../assets/scripts/door.rhai) slides open while its trigger is occupied.
- [Bob pickup](../assets/scripts/bob_pickup.rhai) bobs and spins until collected through its trigger.
- [Light toggle](../assets/scripts/light_toggle.rhai) toggles the entity's color with a key.
- [Easing](../assets/scripts/easing.rhai) provides a shared smooth interpolation function.

See the [component](../src/scripting/mod.rs), [sandbox](../src/scripting/engine.rs) and [panel](../src/scripting/panel.rs).

## Save and load

`save_game("slot1")` and `load_game("slot1")` queue a request at the end of the current start or update frame. The next update sees the restored values. Only one request is handled per frame. Use a pressed key or a one-time event to avoid repeated saves. Invalid slots raise a script error. File errors go to the runtime log.

```rhai
fn start() {
    this.coins = 0;
}
fn update(dt) {
    if key_pressed("f5") {
        set_save_payload(#{ checkpoint: "gate" });
        save_game("slot1");
    }
    if key_pressed("f9") {
        load_game("slot1");
    }
}
```

The shared map returned by `save_payload()` is a copy. Replace it with `set_save_payload(map)`. Use JSON-compatible values. Store per-instance variables on `this`. Numbers, strings, characters, booleans, unit, vectors, arrays and maps are supported. Function pointers and other engine objects cannot be saved.

Version 1 saves store scene name, entity IDs and transforms, elapsed time, script fields and payload. Physics velocities and controller state are reconstructed from recorded physics steps, control inputs, external pose changes and physics requests. No script hooks run during that reconstruction. Save size, memory use and load time grow with the physics session. Use the same scene, physics configuration and engine build. Live changes to physics components, changes to scripts and nondeterministic initial conditions can affect continuation. Stop still restores the original editor scene.

Slots allow letters, numbers, underscores and hyphens up to 64 UTF-8 bytes. Use a name without an extension. Files live under `%APPDATA%/<GameName>/saves/<slot>.json` on Windows, with `XDG_CONFIG_HOME` or `~/.config` as fallbacks. Editor Play uses `Framework3D`. Reusing a slot replaces that save. Changing the game name changes its save directory.
