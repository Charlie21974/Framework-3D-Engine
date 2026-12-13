//! The engine API scripts call. While scripts run, the play-mode state lives in a [`Host`]
//! that the registered functions borrow for the length of one native call.

use std::{cell::RefCell, rc::Rc};

use glam::Vec3;
use rhai::{Array, Dynamic, Engine, EvalAltResult, FLOAT, INT, ImmutableString, Map};
use serde_json::Value;

use crate::{
    components,
    runtime::{Event, Input, Request},
    scene::{Entity, Scene},
};

type Res<T> = Result<T, Box<EvalAltResult>>;

/// Everything a script may touch during one system update.
pub struct Host {
    pub payload: std::collections::BTreeMap<String, Value>,
    pub scene: Scene,
    pub input: Input,
    pub dt: f32,
    pub time: f64,
    /// Events and requests produced by scripts, appended to the frame afterwards.
    pub events: Vec<Event>,
    pub requests: Vec<Request>,
    pub log: Vec<String>,
    /// The entity whose script is running.
    pub entity: u32,
    /// Its script's file or inline label, for log lines.
    pub label: String,
}

impl Host {
    pub fn new(scene: Scene, input: Input, dt: f32, time: f64) -> Self {
        Self {
            payload: Default::default(),
            scene,
            input,
            dt,
            time,
            events: Vec::new(),
            requests: Vec::new(),
            log: Vec::new(),
            entity: 0,
            label: String::new(),
        }
    }

    fn id(&self, id: Option<INT>) -> Result<u32, String> {
        match id {
            None => Ok(self.entity),
            Some(id) => u32::try_from(id).map_err(|_| format!("{id} is not an entity id")),
        }
    }

    fn entity(&mut self, id: Option<INT>) -> Result<&mut Entity, String> {
        let id = self.id(id)?;
        self.scene
            .entities
            .iter_mut()
            .find(|entity| entity.id == id)
            .ok_or_else(|| format!("entity {id} does not exist"))
    }
}

pub type SharedHost = Rc<RefCell<Option<Host>>>;

fn with<T>(host: &SharedHost, work: impl FnOnce(&mut Host) -> Result<T, String>) -> Res<T> {
    let mut host = host.borrow_mut();
    let host = host
        .as_mut()
        .ok_or("the engine API is only available while playing")?;
    work(host).map_err(Into::into)
}

pub fn number(value: &Dynamic) -> Result<f64, String> {
    if let Ok(float) = value.as_float() {
        return Ok(float);
    }
    if let Ok(int) = value.as_int() {
        return Ok(int as f64);
    }
    Err(format!("expected a number, got {}", value.type_name()))
}

fn finite(value: Vec3) -> Result<Vec3, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{value} is not a finite vector"))
    }
}

pub fn to_dynamic(value: &Value) -> Dynamic {
    match value {
        Value::Null => Dynamic::UNIT,
        Value::Bool(flag) => (*flag).into(),
        Value::Number(number) => match number.as_i64() {
            Some(int) => int.into(),
            None => number.as_f64().unwrap_or(0.0).into(),
        },
        Value::String(text) => text.clone().into(),
        Value::Array(items) => Dynamic::from_array(items.iter().map(to_dynamic).collect()),
        Value::Object(map) => Dynamic::from_map(
            map.iter()
                .map(|(key, value)| (key.as_str().into(), to_dynamic(value)))
                .collect(),
        ),
    }
}

pub fn to_json(value: &Dynamic) -> Result<Value, String> {
    if value.is_unit() {
        return Ok(Value::Null);
    }
    if let Ok(flag) = value.as_bool() {
        return Ok(flag.into());
    }
    if let Ok(int) = value.as_int() {
        return Ok(int.into());
    }
    if let Ok(float) = value.as_float() {
        return serde_json::Number::from_f64(float)
            .map(Value::Number)
            .ok_or_else(|| format!("{float} cannot be stored"));
    }
    if let Ok(ch) = value.as_char() {
        return Ok(ch.to_string().into());
    }
    if value.is_string() {
        return Ok(value.to_string().into());
    }
    if let Some(vector) = value.clone().try_cast::<Vec3>() {
        return Ok(serde_json::json!([vector.x, vector.y, vector.z]));
    }
    if value.is_array() {
        let items = value.clone().into_array().unwrap_or_default();
        return items
            .iter()
            .map(to_json)
            .collect::<Result<_, _>>()
            .map(Value::Array);
    }
    if let Some(map) = value.clone().try_cast::<Map>() {
        return map
            .iter()
            .map(|(key, value)| Ok((key.to_string(), to_json(value)?)))
            .collect::<Result<_, String>>()
            .map(Value::Object);
    }
    Err(format!("a {} cannot be stored", value.type_name()))
}

/// The map `on_event` receives: `type` plus the event's fields.
pub fn event_map(event: &Event) -> Map {
    let id = |id: u32| Dynamic::from(INT::from(id));
    let mut map = Map::new();
    let mut put = |key: &str, value: Dynamic| {
        map.insert(key.into(), value);
    };
    match event {
        Event::CollisionStarted { a, b } | Event::CollisionEnded { a, b } => {
            let kind = if matches!(event, Event::CollisionStarted { .. }) {
                "collision_started"
            } else {
                "collision_ended"
            };
            put("type", kind.into());
            put("a", id(*a));
            put("b", id(*b));
        }
        Event::TriggerEntered { trigger, other } | Event::TriggerExited { trigger, other } => {
            let kind = if matches!(event, Event::TriggerEntered { .. }) {
                "trigger_entered"
            } else {
                "trigger_exited"
            };
            put("type", kind.into());
            put("trigger", id(*trigger));
            put("other", id(*other));
        }
        Event::AnimationNotify { entity, name } => {
            put("type", "animation_notify".into());
            put("entity", id(*entity));
            put("name", name.clone().into());
        }
        Event::Custom { name, entity, data } => {
            put("type", "custom".into());
            put("name", name.clone().into());
            put("entity", entity.map_or(Dynamic::UNIT, id));
            put("data", to_dynamic(data));
        }
    }
    map
}

fn vec3_from(values: &[Dynamic]) -> Result<Vec3, String> {
    match values {
        [x, y, z] => Ok(Vec3::new(
            number(x)? as f32,
            number(y)? as f32,
            number(z)? as f32,
        )),
        _ => Err(format!("a vec3 needs 3 numbers, got {}", values.len())),
    }
}

/// Register the vec3 type and math helpers. These need no host.
pub fn declare(engine: &mut Engine) {
    engine.register_type_with_name::<Vec3>("vec3");
    engine.register_fn("vec3", || Vec3::ZERO);
    engine.register_fn("vec3", |x: Dynamic, y: Dynamic, z: Dynamic| -> Res<Vec3> {
        Ok(vec3_from(&[x, y, z])?)
    });
    engine.register_fn("vec3", |items: Array| -> Res<Vec3> {
        Ok(vec3_from(&items)?)
    });
    for (name, get, set) in [
        (
            "x",
            (|v: &mut Vec3| v.x) as fn(&mut Vec3) -> f32,
            (|v: &mut Vec3, x: f32| v.x = x) as fn(&mut Vec3, f32),
        ),
        ("y", |v| v.y, |v, y| v.y = y),
        ("z", |v| v.z, |v, z| v.z = z),
    ] {
        engine.register_get(name, move |v: &mut Vec3| FLOAT::from(get(v)));
        engine.register_set(name, move |v: &mut Vec3, value: Dynamic| -> Res<()> {
            set(v, number(&value)? as f32);
            Ok(())
        });
    }
    engine.register_fn("+", |a: Vec3, b: Vec3| a + b);
    engine.register_fn("-", |a: Vec3, b: Vec3| a - b);
    engine.register_fn("-", |a: Vec3| -a);
    engine.register_fn("*", |a: Vec3, b: Vec3| a * b);
    engine.register_fn("*", |a: Vec3, s: FLOAT| a * s as f32);
    engine.register_fn("*", |a: Vec3, s: INT| a * s as f32);
    engine.register_fn("*", |s: FLOAT, a: Vec3| a * s as f32);
    engine.register_fn("*", |s: INT, a: Vec3| a * s as f32);
    engine.register_fn("/", |a: Vec3, s: FLOAT| a / s as f32);
    engine.register_fn("/", |a: Vec3, s: INT| a / s as f32);
    engine.register_fn("==", |a: Vec3, b: Vec3| a == b);
    engine.register_fn("!=", |a: Vec3, b: Vec3| a != b);
    engine.register_fn("length", |a: &mut Vec3| FLOAT::from(a.length()));
    engine.register_fn("length_squared", |a: &mut Vec3| {
        FLOAT::from(a.length_squared())
    });
    engine.register_fn("normalize", |a: &mut Vec3| a.normalize_or_zero());
    engine.register_fn("dot", |a: Vec3, b: Vec3| FLOAT::from(a.dot(b)));
    engine.register_fn("cross", |a: Vec3, b: Vec3| a.cross(b));
    engine.register_fn("distance", |a: Vec3, b: Vec3| FLOAT::from(a.distance(b)));
    engine.register_fn("to_string", |a: &mut Vec3| {
        format!("vec3({}, {}, {})", a.x, a.y, a.z)
    });
    engine.register_fn("to_debug", |a: &mut Vec3| {
        format!("vec3({}, {}, {})", a.x, a.y, a.z)
    });
    engine.register_fn("to_array", |a: &mut Vec3| -> Array {
        vec![
            FLOAT::from(a.x).into(),
            FLOAT::from(a.y).into(),
            FLOAT::from(a.z).into(),
        ]
    });
    engine.register_fn(
        "lerp",
        |a: Dynamic, b: Dynamic, t: Dynamic| -> Res<Dynamic> {
            let t = number(&t)?;
            if let (Some(a), Some(b)) = (a.clone().try_cast::<Vec3>(), b.clone().try_cast::<Vec3>())
            {
                return Ok(Dynamic::from(a.lerp(b, t as f32)));
            }
            let (a, b) = (number(&a)?, number(&b)?);
            Ok(Dynamic::from_float(a + (b - a) * t))
        },
    );
    engine.register_fn(
        "clamp",
        |x: Dynamic, low: Dynamic, high: Dynamic| -> Res<Dynamic> {
            if let (Ok(x), Ok(low), Ok(high)) = (x.as_int(), low.as_int(), high.as_int()) {
                return Ok(Dynamic::from_int(x.max(low).min(high)));
            }
            let (x, low, high) = (number(&x)?, number(&low)?, number(&high)?);
            Ok(Dynamic::from_float(x.max(low).min(high)))
        },
    );
}

/// Register the functions that read and change the playing scene.
pub fn register(engine: &mut Engine, host: &SharedHost) {
    declare(engine);

    for (name, load) in [("save_game", false), ("load_game", true)] {
        let h = host.clone();
        engine.register_fn(name, move |slot: &str| -> Res<()> {
            with(&h, |h| {
                crate::runtime::validate_slot(slot)?;
                h.requests.push(if load {
                    Request::LoadGame(slot.into())
                } else {
                    Request::SaveGame(slot.into())
                });
                Ok(())
            })
        });
    }
    let h = host.clone();
    engine.register_fn("set_save_payload", move |map: Map| -> Res<()> {
        with(&h, |h| {
            h.payload = map
                .iter()
                .map(|(k, v)| Ok((k.to_string(), to_json(v)?)))
                .collect::<Result<_, String>>()?;
            Ok(())
        })
    });
    let h = host.clone();
    engine.register_fn("save_payload", move || -> Res<Map> {
        with(&h, |h| {
            Ok(h.payload
                .iter()
                .map(|(k, v)| (k.as_str().into(), to_dynamic(v)))
                .collect())
        })
    });
    // Logging: print/debug and log/warn all go to the runtime log.
    for (name, prefix) in [("log", ""), ("warn", "warning: ")] {
        let h = host.clone();
        engine.register_fn(name, move |message: Dynamic| -> Res<()> {
            with(&h, |h| {
                h.log.push(format!("{}: {prefix}{message}", h.label));
                Ok(())
            })
        });
    }
    let h = host.clone();
    engine.on_print(move |text| {
        if let Some(h) = h.borrow_mut().as_mut() {
            h.log.push(format!("{}: {text}", h.label));
        }
    });
    let h = host.clone();
    engine.on_debug(move |text, _, position| {
        if let Some(h) = h.borrow_mut().as_mut() {
            let line = position.line().map_or(String::new(), |l| format!(":{l}"));
            h.log.push(format!("{}{line}: {text}", h.label));
        }
    });

    // Time.
    let h = host.clone();
    engine.register_fn("dt", move || with(&h, |h| Ok(FLOAT::from(h.dt))));
    let h = host.clone();
    engine.register_fn("time", move || with(&h, |h| Ok(h.time)));

    // Entities.
    let h = host.clone();
    engine.register_fn("entity_id", move || with(&h, |h| Ok(INT::from(h.entity))));
    let h = host.clone();
    engine.register_fn("exists", move |id: INT| {
        with(&h, |h| Ok(h.entity(Some(id)).is_ok()))
    });
    let h = host.clone();
    engine.register_fn("find", move |name: &str| {
        with(&h, |h| {
            Ok(h.scene
                .entities
                .iter()
                .find(|entity| entity.name == name)
                .map_or(Dynamic::UNIT, |entity| INT::from(entity.id).into()))
        })
    });
    let h = host.clone();
    engine.register_fn("find_all", move |name: &str| {
        with(&h, |h| {
            Ok(h.scene
                .entities
                .iter()
                .filter(|entity| entity.name == name)
                .map(|entity| INT::from(entity.id).into())
                .collect::<Array>())
        })
    });
    for (name, with_id) in [("name", false), ("name", true)] {
        let h = host.clone();
        if with_id {
            engine.register_fn(name, move |id: INT| {
                with(&h, |h| Ok(h.entity(Some(id))?.name.clone()))
            });
        } else {
            engine.register_fn(name, move || with(&h, |h| Ok(h.entity(None)?.name.clone())));
        }
    }
    let h = host.clone();
    engine.register_fn("parent", move |id: INT| {
        with(&h, |h| {
            Ok(h.entity(Some(id))?
                .parent
                .map_or(Dynamic::UNIT, |p| INT::from(p).into()))
        })
    });

    // Transforms: position/rotation (Euler degrees)/scale, local to the parent.
    type Field = fn(&mut Entity) -> &mut Vec3;
    let fields: [(&str, Field); 3] = [
        ("position", |e| &mut e.transform.position),
        ("rotation", |e| &mut e.transform.rotation),
        ("scale", |e| &mut e.transform.scale),
    ];
    for (name, field) in fields {
        let h = host.clone();
        engine.register_fn(name, move || with(&h, |h| Ok(*field(h.entity(None)?))));
        let h = host.clone();
        engine.register_fn(name, move |id: INT| {
            with(&h, |h| Ok(*field(h.entity(Some(id))?)))
        });
        let setter = format!("set_{name}");
        let h = host.clone();
        engine.register_fn(&setter, move |value: Vec3| {
            with(&h, |h| {
                *field(h.entity(None)?) = finite(value)?;
                Ok(())
            })
        });
        let h = host.clone();
        engine.register_fn(&setter, move |id: INT, value: Vec3| {
            with(&h, |h| {
                *field(h.entity(Some(id))?) = finite(value)?;
                Ok(())
            })
        });
    }
    let h = host.clone();
    engine.register_fn("world_position", move || {
        with(&h, |h| {
            let id = h.entity;
            Ok(h.scene.world_matrix(id).transform_point3(Vec3::ZERO))
        })
    });
    let h = host.clone();
    engine.register_fn("world_position", move |id: INT| {
        with(&h, |h| {
            let id = h.entity(Some(id))?.id;
            Ok(h.scene.world_matrix(id).transform_point3(Vec3::ZERO))
        })
    });

    // Visibility and base color.
    let h = host.clone();
    engine.register_fn("visible", move || with(&h, |h| Ok(!h.entity(None)?.hidden)));
    let h = host.clone();
    engine.register_fn("set_visible", move |shown: bool| {
        with(&h, |h| {
            h.entity(None)?.hidden = !shown;
            Ok(())
        })
    });
    let h = host.clone();
    engine.register_fn("set_visible", move |id: INT, shown: bool| {
        with(&h, |h| {
            h.entity(Some(id))?.hidden = !shown;
            Ok(())
        })
    });
    let h = host.clone();
    engine.register_fn("color", move || {
        with(&h, |h| Ok(Vec3::from(h.entity(None)?.material.color)))
    });
    let h = host.clone();
    engine.register_fn("set_color", move |color: Vec3| {
        with(&h, |h| {
            h.entity(None)?.material.color = finite(color)?.clamp(Vec3::ZERO, Vec3::ONE).into();
            Ok(())
        })
    });

    // Components as maps.
    let get = |h: &mut Host, id: Option<INT>, key: &str| -> Result<Dynamic, String> {
        Ok(h.entity(id)?
            .components
            .get(key)
            .map_or(Dynamic::UNIT, to_dynamic))
    };
    let set = |h: &mut Host, id: Option<INT>, key: &str, data: &Dynamic| -> Result<(), String> {
        let value = to_json(data)?;
        let entity = h.entity(id)?;
        if let Some(info) = components::info(key) {
            (info.validate)(&value).map_err(|error| format!("invalid {key}: {error}"))?;
        }
        entity.components.insert(key.to_owned(), value);
        Ok(())
    };
    let h = host.clone();
    engine.register_fn("get_component", move |key: &str| {
        with(&h, |h| get(h, None, key))
    });
    let h = host.clone();
    engine.register_fn("get_component", move |id: INT, key: &str| {
        with(&h, |h| get(h, Some(id), key))
    });
    let h = host.clone();
    engine.register_fn("set_component", move |key: &str, data: Dynamic| {
        with(&h, |h| set(h, None, key, &data))
    });
    let h = host.clone();
    engine.register_fn("set_component", move |id: INT, key: &str, data: Dynamic| {
        with(&h, |h| set(h, Some(id), key, &data))
    });
    let h = host.clone();
    engine.register_fn("has_component", move |key: &str| {
        with(&h, |h| Ok(h.entity(None)?.components.contains_key(key)))
    });
    let h = host.clone();
    engine.register_fn("has_component", move |id: INT, key: &str| {
        with(&h, |h| Ok(h.entity(Some(id))?.components.contains_key(key)))
    });

    // Input.
    let h = host.clone();
    engine.register_fn("key_held", move |key: &str| {
        with(&h, |h| Ok(h.input.held(&key.to_ascii_lowercase())))
    });
    let h = host.clone();
    engine.register_fn("key_pressed", move |key: &str| {
        with(&h, |h| Ok(h.input.pressed(&key.to_ascii_lowercase())))
    });
    let h = host.clone();
    engine.register_fn("axis", move |negative: &str, positive: &str| {
        with(&h, |h| {
            Ok(FLOAT::from(h.input.axis(
                &negative.to_ascii_lowercase(),
                &positive.to_ascii_lowercase(),
            )))
        })
    });
    let h = host.clone();
    engine.register_fn("mouse_delta", move || {
        with(&h, |h| Ok(h.input.mouse_delta.extend(0.0)))
    });
    let h = host.clone();
    engine.register_fn("mouse_button", move |button: INT| {
        with(&h, |h| {
            Ok(usize::try_from(button)
                .ok()
                .and_then(|b| h.input.mouse_buttons.get(b).copied())
                .unwrap_or(false))
        })
    });
    let h = host.clone();
    engine.register_fn("scroll", move || {
        with(&h, |h| Ok(FLOAT::from(h.input.scroll)))
    });

    // Events.
    let h = host.clone();
    engine.register_fn("emit", move |name: &str| {
        with(&h, |h| {
            let entity = Some(h.entity);
            h.events.push(Event::Custom {
                name: name.into(),
                entity,
                data: Value::Null,
            });
            Ok(())
        })
    });
    let h = host.clone();
    engine.register_fn("emit", move |name: &str, data: Dynamic| {
        with(&h, |h| {
            let data = to_json(&data)?;
            let entity = Some(h.entity);
            h.events.push(Event::Custom {
                name: name.into(),
                entity,
                data,
            });
            Ok(())
        })
    });

    // Requests to physics, audio and animation.
    fn request(h: &SharedHost, make: impl FnOnce(&Host) -> Result<Request, String>) -> Res<()> {
        with(h, |host| {
            let request = make(host)?;
            host.requests.push(request);
            Ok(())
        })
    }
    let h = host.clone();
    engine.register_fn("request", move |name: &str, data: Dynamic| {
        request(&h, move |host| {
            Ok(Request::Custom {
                name: name.into(),
                entity: Some(host.entity),
                data: to_json(&data)?,
            })
        })
    });
    type VectorRequest = fn(u32, Vec3) -> Request;
    let vector_requests: [(&str, VectorRequest); 3] = [
        ("apply_impulse", |entity, impulse| Request::ApplyImpulse {
            entity,
            impulse,
        }),
        ("set_velocity", |entity, velocity| Request::SetVelocity {
            entity,
            velocity,
        }),
        ("teleport", |entity, position| Request::Teleport {
            entity,
            position,
        }),
    ];
    for (name, make) in vector_requests {
        let h = host.clone();
        engine.register_fn(name, move |value: Vec3| {
            request(&h, move |host| Ok(make(host.entity, finite(value)?)))
        });
        let h = host.clone();
        engine.register_fn(name, move |id: INT, value: Vec3| {
            request(&h, move |host| Ok(make(host.id(Some(id))?, finite(value)?)))
        });
    }
    let h = host.clone();
    engine.register_fn("play_sound", move |clip: ImmutableString| {
        request(&h, move |host| {
            Ok(Request::PlaySound {
                entity: Some(host.entity),
                clip: clip.to_string(),
                volume: 1.0,
            })
        })
    });
    let h = host.clone();
    engine.register_fn(
        "play_sound",
        move |clip: ImmutableString, volume: Dynamic| {
            request(&h, move |host| {
                Ok(Request::PlaySound {
                    entity: Some(host.entity),
                    clip: clip.to_string(),
                    volume: number(&volume)? as f32,
                })
            })
        },
    );
    let h = host.clone();
    engine.register_fn("play_animation", move |clip: ImmutableString| {
        request(&h, move |host| {
            Ok(Request::PlayAnimation {
                entity: host.entity,
                clip: clip.to_string(),
                blend_seconds: 0.2,
            })
        })
    });
    let h = host.clone();
    engine.register_fn(
        "play_animation",
        move |clip: ImmutableString, blend: Dynamic| {
            request(&h, move |host| {
                Ok(Request::PlayAnimation {
                    entity: host.entity,
                    clip: clip.to_string(),
                    blend_seconds: number(&blend)? as f32,
                })
            })
        },
    );
    let h = host.clone();
    engine.register_fn(
        "set_animation_parameter",
        move |name: ImmutableString, value: Dynamic| {
            request(&h, move |host| {
                Ok(Request::SetAnimationParameter {
                    entity: host.entity,
                    name: name.to_string(),
                    value: number(&value)? as f32,
                })
            })
        },
    );
}
