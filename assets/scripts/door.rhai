// Door: slides open while something is inside its trigger, then closes again.
//
// Parameters (all optional):
//   trigger  name of the trigger entity (default: this entity)
//   offset   [x, y, z] the door moves by when open (default: [0, 2, 0])
//   speed    opens per second (default: 1.5)

import "easing" as easing;

fn start() {
    this.closed = position();
    this.opened = this.closed + vec3(this.offset ?? [0.0, 2.0, 0.0]);
    this.trigger_id = if this.trigger == () { entity_id() } else { find(this.trigger) };
    if this.trigger_id == () {
        warn(`no trigger named "${this.trigger}"; the door stays shut`);
    }
    this.inside = 0;
    this.amount = 0.0;
}

fn on_event(event) {
    if event.type == "trigger_entered" && event.trigger == this.trigger_id {
        this.inside += 1;
        if this.inside == 1 {
            play_sound("door_open");
            log("door opening");
        }
    } else if event.type == "trigger_exited" && event.trigger == this.trigger_id {
        this.inside = max(this.inside - 1, 0);
    }
}

fn update(dt) {
    let step = dt * (this.speed ?? 1.5);
    let target = if this.inside > 0 { 1.0 } else { 0.0 };
    this.amount = if this.amount < target {
        min(this.amount + step, target)
    } else {
        max(this.amount - step, target)
    };
    set_position(lerp(this.closed, this.opened, easing::smooth(this.amount)));
}
