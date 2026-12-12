//! Security for the AI tool layer: the project permission file, path confinement,
//! secret redaction and the JSONL operation log.
//!
//! The tool layer never reads environment secrets or API keys. Everything it returns or
//! logs passes through [`redact`].

use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Component, Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::Deserialize;
use serde_json::{Value, json};

use super::{Outcome, Source, tools::Tool};

pub const STATE_DIR: &str = ".framework3d";
pub const PERMISSIONS_FILE: &str = "permissions.json";
pub const LOG_FILE: &str = "ai-log.jsonl";
/// Longest input or result text written to one log line.
const LOG_TEXT_LIMIT: usize = 4096;

/// `.framework3d/permissions.json`: patterns are a tool name, a category or `*`.
/// Deny wins. Allow pre-confirms destructive tools.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Permissions {
    #[serde(default)]
    pub allow: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
}

impl Permissions {
    /// A missing file allows nothing extra. A malformed file fails closed.
    pub fn load(root: &Path) -> Result<Self, String> {
        let path = confine(root, &format!("{STATE_DIR}/{PERMISSIONS_FILE}"))?;
        match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map_err(|error| {
                format!(
                    "{STATE_DIR}/{PERMISSIONS_FILE} is invalid, so every tool is blocked: {error}"
                )
            }),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(format!(
                "Could not read {STATE_DIR}/{PERMISSIONS_FILE}: {error}"
            )),
        }
    }

    fn matches(patterns: &[String], tool: &Tool) -> bool {
        patterns
            .iter()
            .any(|pattern| pattern == "*" || pattern == tool.name || pattern == tool.category)
    }

    pub fn denies(&self, tool: &Tool) -> bool {
        Self::matches(&self.deny, tool)
    }

    pub fn allows(&self, tool: &Tool) -> bool {
        !self.denies(tool) && Self::matches(&self.allow, tool)
    }
}

/// Resolve `path` (relative to the root, or absolute) and refuse anything outside the
/// project root, including `..` components and symlinks that lead out.
pub fn confine(root: &Path, path: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|error| format!("The project root is not accessible: {error}"))?;
    let candidate = Path::new(path);
    if path.trim().is_empty() {
        return Err("The path is empty".into());
    }
    if candidate
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!("{path}: '..' is not allowed in tool paths"));
    }
    #[cfg(windows)]
    if candidate
        .components()
        .any(|part| matches!(part, Component::Normal(name) if name.to_string_lossy().contains(':')))
    {
        return Err("Alternate data streams are not allowed in tool paths".into());
    }
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        root.join(candidate)
    };
    // Canonicalize the deepest existing ancestor, then append the parts that don't exist yet.
    let mut existing = joined.as_path();
    let mut rest = Vec::new();
    while !existing.try_exists().map_err(|error| error.to_string())? {
        if fs::symlink_metadata(existing).is_ok() {
            return Err(format!("{path}: dangling link"));
        }
        let name = existing
            .file_name()
            .ok_or_else(|| format!("{path} is not a valid path"))?;
        rest.push(name.to_owned());
        existing = existing
            .parent()
            .ok_or_else(|| format!("{path} is not a valid path"))?;
    }
    let mut resolved = existing
        .canonicalize()
        .map_err(|error| format!("{path}: {error}"))?;
    for part in rest.iter().rev() {
        resolved.push(part);
    }
    if !resolved.starts_with(&root) {
        return Err(format!("{path} is outside the project root"));
    }
    Ok(resolved)
}

/// Skip links during recursive walks, including Windows junctions.
pub fn is_link(path: &Path) -> bool {
    let Ok(meta) = path.symlink_metadata() else {
        return true;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

/// A path for output: relative to the root with forward slashes when inside it.
pub fn display(root: &Path, path: &Path) -> String {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let path = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    match path.strip_prefix(&root) {
        Ok(relative) => relative.to_string_lossy().replace('\\', "/"),
        Err(_) => path.to_string_lossy().replace('\\', "/"),
    }
}

/// Prefixes of well-known credential formats.
const TOKEN_PREFIXES: &[&str] = &[
    "sk-",
    "sk_live_",
    "sk_test_",
    "rk_live_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "glpat-",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "AKIA",
    "ASIA",
    "AIza",
    "hf_",
    "npm_",
    "pypi-",
];
/// Names whose assigned value is treated as a secret (`name: value`, `name=value`).
const SECRET_NAMES: &[&str] = &[
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "token",
    "password",
    "passwd",
    "authorization",
    "access_key",
    "private_key",
    "client_secret",
    "bearer",
];
const MASK: &str = "[REDACTED]";

fn token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Replace anything that looks like a credential with `[REDACTED]`.
pub fn redact(text: &str) -> String {
    let text = redact_pem(text);
    let text = redact_prefixed(&text);
    redact_assignments(&text)
}

fn redact_pem(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("-----BEGIN") {
        let header = rest[start + 10..]
            .find("-----")
            .map_or("", |end| &rest[start..start + 10 + end]);
        if !header.contains("PRIVATE KEY") {
            out.push_str(&rest[..start + 10]);
            rest = &rest[start + 10..];
            continue;
        }
        out.push_str(&rest[..start]);
        out.push_str(MASK);
        let after = &rest[start..];
        match after.find("-----END") {
            Some(end) => {
                let tail = &after[end + 8..];
                let close = tail.find("-----").map_or(tail.len(), |i| i + 5);
                rest = &tail[close..];
            }
            None => rest = "",
        }
    }
    out.push_str(rest);
    out
}

fn redact_prefixed(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let boundary = i == 0 || !token_char(chars[i - 1]);
        if boundary {
            let rest: String = chars[i..chars.len().min(i + 12)].iter().collect();
            if TOKEN_PREFIXES.iter().any(|prefix| rest.starts_with(prefix)) {
                let end = (i..chars.len())
                    .find(|&j| !token_char(chars[j]))
                    .unwrap_or(chars.len());
                if end - i >= 20 {
                    out.push_str(MASK);
                    i = end;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn redact_assignments(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    let mut i = 0;
    while i < bytes.len() {
        if !text.is_char_boundary(i) {
            i += 1;
            continue;
        }
        let Some(name) = SECRET_NAMES
            .iter()
            .find(|name| lower[i..].starts_with(*name))
        else {
            i += 1;
            continue;
        };
        let boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let mut j = i + name.len();
        if !boundary {
            i = j;
            continue;
        }
        // Allow suffixes such as `api_key_prod` or `token_value`.
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        while j < bytes.len() && matches!(bytes[j], b'"' | b'\'' | b' ' | b'\t') {
            j += 1;
        }
        let bearer = *name == "bearer";
        if j < bytes.len() && matches!(bytes[j], b':' | b'=') {
            j += 1;
        } else if !bearer {
            i = j.max(i + 1);
            continue;
        }
        while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
            j += 1;
        }
        let quote = bytes.get(j).copied().filter(|b| matches!(b, b'"' | b'\''));
        if quote.is_some() {
            j += 1;
        }
        if lower[j..].starts_with("bearer ") || lower[j..].starts_with("basic ") {
            j += if lower[j..].starts_with("basic ") {
                6
            } else {
                7
            };
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
        }
        let start = j;
        if let Some(quote) = quote {
            while j < bytes.len() && bytes[j] != quote {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 1;
                }
                j += 1;
            }
        } else {
            while j < bytes.len()
                && !bytes[j].is_ascii_whitespace()
                && !matches!(bytes[j], b'"' | b'\'' | b',' | b';' | b'}' | b'&' | b')')
            {
                j += 1;
            }
        }
        if j > start && !lower[i..].starts_with("token_count") {
            out.push_str(&text[copied..start]);
            out.push_str(MASK);
            copied = j;
        }
        i = j.max(i + 1);
    }
    out.push_str(&text[copied..]);
    out
}

/// Redact every string in a JSON value.
pub fn redact_value(value: Value) -> Value {
    match value {
        Value::String(text) => Value::String(redact(&text)),
        Value::Array(items) => Value::Array(items.into_iter().map(redact_value).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    let lower = key.to_ascii_lowercase();
                    let secret = SECRET_NAMES
                        .iter()
                        .any(|name| lower == *name || lower.ends_with(&format!("_{name}")));
                    (
                        redact(&key),
                        if secret {
                            json!(MASK)
                        } else {
                            redact_value(value)
                        },
                    )
                })
                .collect(),
        ),
        other => other,
    }
}

fn clip(text: String) -> String {
    if text.len() <= LOG_TEXT_LIMIT {
        return text;
    }
    let mut end = LOG_TEXT_LIMIT;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… ({} bytes)", &text[..end], text.len())
}

/// A one-line summary of a result for the log and the AI panel.
pub fn summarize(outcome: &Outcome) -> String {
    match outcome {
        Ok(value) => {
            let text = match value {
                Value::Object(map) => {
                    let keys: Vec<String> = map
                        .iter()
                        .take(6)
                        .map(|(key, value)| match value {
                            Value::String(s) if s.len() <= 60 => format!("{key}={s}"),
                            Value::Number(n) => format!("{key}={n}"),
                            Value::Bool(b) => format!("{key}={b}"),
                            Value::Array(a) => format!("{key}=[{}]", a.len()),
                            _ => key.clone(),
                        })
                        .collect();
                    keys.join(" ")
                }
                other => other.to_string(),
            };
            text.chars().take(200).collect()
        }
        Err(error) => error.chars().take(200).collect(),
    }
}

/// Append one call to `.framework3d/ai-log.jsonl` under the project root.
pub fn log_call(
    root: &Path,
    source: Source,
    tool: &str,
    input: &Value,
    outcome: &Outcome,
    elapsed: Duration,
) -> std::io::Result<()> {
    let path = confine(root, &format!("{STATE_DIR}/{LOG_FILE}")).map_err(std::io::Error::other)?;
    fs::create_dir_all(
        path.parent()
            .ok_or_else(|| std::io::Error::other("Missing log directory"))?,
    )?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let input = clip(redact_value(input.clone()).to_string());
    let line = json!({
        "time": iso_time(now),
        "unix": now,
        "source": source.as_str(),
        "tool": redact(tool),
        "input": input,
        "ok": outcome.is_ok(),
        "summary": redact(&summarize(outcome)),
        "ms": elapsed.as_millis() as u64,
    });
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(format!("{line}\n").as_bytes())
}

/// The last `limit` log records, oldest first.
pub fn read_log(root: &Path, limit: usize) -> Vec<Value> {
    let Ok(path) = confine(root, &format!("{STATE_DIR}/{LOG_FILE}")) else {
        return Vec::new();
    };
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<&str> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    lines[lines.len().saturating_sub(limit)..]
        .iter()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// `2026-12-11T09:30:00Z` from Unix seconds.
pub fn iso_time(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rem = seconds % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_keys_tokens_and_private_keys() {
        let cases = [
            ("key sk-abcdefghijklmnopqrstuvwx end", "key [REDACTED] end"),
            ("ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123", "[REDACTED]"),
            ("AKIAABCDEFGHIJKLMNOP", "[REDACTED]"),
            (
                "OPENAI_API_KEY=abcd1234efgh5678",
                "OPENAI_API_KEY=[REDACTED]",
            ),
            (
                r#"{"token": "abcdefgh12345"}"#,
                r#"{"token": "[REDACTED]"}"#,
            ),
            (
                "Authorization: Bearer abc.def.ghi.jkl",
                "Authorization: Bearer [REDACTED]",
            ),
            ("password = hunter2hunter2", "password = [REDACTED]"),
            ("password='two words'", "password='[REDACTED]'"),
            (
                "Authorization: Basic abc",
                "Authorization: Basic [REDACTED]",
            ),
            (
                "a\n-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----\nb",
                "a\n[REDACTED]\nb",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(redact(input), expected, "{input}");
        }
        // Ordinary text stays as it is.
        for safe in [
            "token_count: 5",
            "Pine Grove (1)",
            "skeleton-key",
            "test result: ok. 12 passed",
            "-----BEGIN CERTIFICATE-----",
        ] {
            assert_eq!(redact(safe), safe);
        }
    }

    #[test]
    fn confines_paths_to_the_project_root() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        fs::create_dir_all(root.join("scenes")).unwrap();
        let inside = confine(root, "scenes/new.fw3d").unwrap();
        assert!(inside.starts_with(root.canonicalize().unwrap()));
        assert!(confine(root, "not/yet/there.fw3d").is_ok());
        #[cfg(windows)]
        assert!(confine(root, "scene.fw3d:stream.fw3d").is_err());
        for bad in ["../escape.fw3d", "scenes/../../x", ""] {
            assert!(confine(root, bad).is_err(), "{bad}");
        }
        let outside = tempfile::tempdir().unwrap();
        let absolute = outside.path().join("x.fw3d");
        assert!(confine(root, absolute.to_str().unwrap()).is_err());
        assert_eq!(display(root, &inside), "scenes/new.fw3d");
    }

    #[test]
    fn formats_utc_times() {
        assert_eq!(iso_time(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_time(1_765_445_400), "2025-12-11T09:30:00Z");
        assert_eq!(iso_time(951_782_400), "2000-02-29T00:00:00Z");
    }
}
