// Pickup: bobs and spins in place; collected when something enters its own trigger.
//
// Parameters (all optional):
//   height  bob amplitude (default: 0.25)
//   speed   bob speed in radians per second (default: 2.0)
//   spin    degrees per second around Y (default: 90)

fn start() {
    this.base = position();
    this.phase = 0.0;
    this.collected = false;
}

fn update(dt) {
    if this.collected {
        return;
    }
    this.phase += dt * (this.speed ?? 2.0);
    let p = this.base;
    set_position(vec3(p.x, p.y + (this.height ?? 0.25) * sin(this.phase), p.z));
    let r = rotation();
    set_rotation(vec3(r.x, (r.y + (this.spin ?? 90.0) * dt) % 360.0, r.z));
}

fn on_event(event) {
    if !this.collected && event.type == "trigger_entered" && event.trigger == entity_id() {
        this.collected = true;
        set_visible(false);
        play_sound("pickup");
        emit("pickup_collected", #{ by: event.other });
    }
}
