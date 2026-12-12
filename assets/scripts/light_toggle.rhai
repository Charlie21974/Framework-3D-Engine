// Light toggle: a key switches the light on and off.
//
// The engine has no light component yet, so this script dims the object's own color
// (a lamp bulb, say) and, if the entity has a "light" component, flips its "enabled" field.
//
// Parameters (all optional):
//   key  key name as egui reports it, lowercase (default: "l")
//   on   initial state (default: true)

fn start() {
    this.lit = color();
    this.on = this.on ?? true;
    apply(this);
}

fn update(dt) {
    if key_pressed(this.key ?? "l") {
        this.on = !this.on;
        apply(this);
        play_sound("switch");
        emit("light_toggled", #{ on: this.on });
    }
}

fn apply(state) {
    set_color(if state.on { state.lit } else { state.lit * 0.15 });
    if has_component("light") {
        let light = get_component("light");
        light.enabled = state.on;
        set_component("light", light);
    }
}
