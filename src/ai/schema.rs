//! A small JSON Schema validator for tool input (the subset the registry uses) and
//! RFC 7396 JSON merge patch.

use serde_json::Value;

/// Validate `value` against `schema`. Supported keywords: `type` (string or list),
/// `enum`, `minimum`, `maximum`, `maxLength`, `items`, `minItems`, `maxItems`,
/// `properties`, `required` and `additionalProperties: false`.
pub fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    check(schema, value, "input")
}

fn type_matches(name: &str, value: &Value) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => {
            value.is_i64()
                || value.is_u64()
                || value.as_f64().is_some_and(|n| n.fract() == 0.0)
        }
        _ => true,
    }
}

fn check(schema: &Value, value: &Value, path: &str) -> Result<(), String> {
    if let Some(types) = schema.get("type") {
        let names: Vec<&str> = match types {
            Value::String(name) => vec![name.as_str()],
            Value::Array(list) => list.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !names.is_empty() && !names.iter().any(|name| type_matches(name, value)) {
            return Err(format!("{path} must be {}", names.join(" or ")));
        }
    }
    if let Some(options) = schema.get("enum").and_then(Value::as_array)
        && !options.contains(value)
    {
        let list: Vec<String> = options.iter().map(Value::to_string).collect();
        return Err(format!("{path} must be one of {}", list.join(", ")));
    }
    match value {
        Value::Number(number) => {
            let n = number.as_f64().unwrap_or(f64::NAN);
            if let Some(min) = schema.get("minimum").and_then(Value::as_f64)
                && !(n >= min)
            {
                return Err(format!("{path} must be at least {min}"));
            }
            if let Some(max) = schema.get("maximum").and_then(Value::as_f64)
                && !(n <= max)
            {
                return Err(format!("{path} must be at most {max}"));
            }
        }
        Value::String(text) => {
            if let Some(max) = schema.get("maxLength").and_then(Value::as_u64)
                && text.chars().count() as u64 > max
            {
                return Err(format!("{path} must be at most {max} characters"));
            }
        }
        Value::Array(items) => {
            let len = items.len() as u64;
            if let Some(min) = schema.get("minItems").and_then(Value::as_u64)
                && len < min
            {
                return Err(format!("{path} needs at least {min} items"));
            }
            if let Some(max) = schema.get("maxItems").and_then(Value::as_u64)
                && len > max
            {
                return Err(format!("{path} takes at most {max} items"));
            }
            if let Some(item_schema) = schema.get("items") {
                for (index, item) in items.iter().enumerate() {
                    check(item_schema, item, &format!("{path}[{index}]"))?;
                }
            }
        }
        Value::Object(map) => {
            let properties = schema.get("properties").and_then(Value::as_object);
            for required in schema
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                if !map.contains_key(required) {
                    return Err(format!("{path}.{required} is required"));
                }
            }
            let closed = schema.get("additionalProperties") == Some(&Value::Bool(false));
            for (key, item) in map {
                match properties.and_then(|properties| properties.get(key)) {
                    Some(property) => check(property, item, &format!("{path}.{key}"))?,
                    None if closed => {
                        let known: Vec<&str> = properties
                            .map(|p| p.keys().map(String::as_str).collect())
                            .unwrap_or_default();
                        return Err(format!(
                            "{path}.{key} is not a known field (expected: {})",
                            known.join(", ")
                        ));
                    }
                    None => {}
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Apply an RFC 7396 merge patch: objects merge recursively, `null` removes a key and
/// anything else replaces the target.
pub fn merge_patch(target: &mut Value, patch: &Value) {
    let Value::Object(patch) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = Value::Object(Default::default());
    }
    let Value::Object(map) = target else {
        return;
    };
    for (key, value) in patch {
        if value.is_null() {
            map.remove(key);
        } else {
            merge_patch(map.entry(key.clone()).or_insert(Value::Null), value);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn validates_types_ranges_required_and_unknown_fields() {
        let schema = json!({
            "type": "object",
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "name": {"type": "string", "maxLength": 4},
                "v": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "mode": {"enum": ["a", "b"]},
                "parent": {"type": ["integer", "null"]}
            },
            "required": ["id"],
            "additionalProperties": false
        });
        assert!(validate(&schema, &json!({"id": 2, "v": [1, 2.5, 3], "parent": null})).is_ok());
        assert!(validate(&schema, &json!({"id": 2.0})).is_ok());
        for (bad, message) in [
            (json!({}), "input.id is required"),
            (json!({"id": 0}), "at least 1"),
            (json!({"id": 1.5}), "integer"),
            (json!({"id": 1, "name": "toolong"}), "at most 4"),
            (json!({"id": 1, "v": [1, 2]}), "at least 3"),
            (json!({"id": 1, "v": [1, "x", 3]}), "input.v[1]"),
            (json!({"id": 1, "mode": "c"}), "one of"),
            (json!({"id": 1, "extra": true}), "not a known field"),
            (json!([]), "must be object"),
        ] {
            let error = validate(&schema, &bad).unwrap_err();
            assert!(error.contains(message), "{bad}: {error}");
        }
    }

    #[test]
    fn merge_patch_follows_rfc_7396() {
        let mut doc = json!({"a": "b", "c": {"d": "e", "f": "g"}, "list": [1, 2]});
        merge_patch(
            &mut doc,
            &json!({"a": "z", "c": {"f": null, "h": 1}, "list": [3]}),
        );
        assert_eq!(doc, json!({"a": "z", "c": {"d": "e", "h": 1}, "list": [3]}));
    }
}
