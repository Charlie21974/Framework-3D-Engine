//! Running child processes for tools (cargo, headless capture) with a timeout and a
//! summarized output.

use std::{
    io::Read,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

pub struct Run {
    pub success: bool,
    pub status: String,
    pub output: String,
    pub seconds: f64,
}

/// Run a program in `dir`, collecting stdout and stderr. The child is killed after
/// `timeout_secs`.
pub fn run(program: &Path, args: &[String], dir: &Path, timeout_secs: u64) -> Result<Run, String> {
    let started = Instant::now();
    let mut child = Command::new(program)
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| format!("Could not start {}: {error}", program.display()))?;
    let readers: Vec<_> = [
        child
            .stdout
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
        child
            .stderr
            .take()
            .map(|s| Box::new(s) as Box<dyn Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|mut stream| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = stream.read_to_end(&mut bytes);
            String::from_utf8_lossy(&bytes).into_owned()
        })
    })
    .collect();
    let deadline = started + Duration::from_secs(timeout_secs);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => thread::sleep(Duration::from_millis(50)),
            Err(error) => return Err(error.to_string()),
        }
    };
    // Descendants may still hold the pipes after the direct child has timed out.
    let output = readers
        .into_iter()
        .filter(|reader| status.is_some() || reader.is_finished())
        .filter_map(|reader| reader.join().ok())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(Run {
        success: status.is_some_and(|s| s.success()),
        status: match status {
            Some(status) => status
                .code()
                .map_or_else(|| "terminated".into(), |code| format!("exit code {code}")),
            None => format!("timed out after {timeout_secs} s"),
        },
        output,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The last `lines` lines of some output.
pub fn tail(output: &str, lines: usize) -> String {
    let all: Vec<&str> = output.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// A compact summary of a cargo build or test run.
pub fn summarize_cargo(args: &[String], run: &Run, test: bool) -> Value {
    let lines: Vec<&str> = run.output.lines().collect();
    let errors: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| {
            line.contains("error[") || line.contains(": error") || line.starts_with("error")
        })
        .take(20)
        .collect();
    let warnings = lines
        .iter()
        .filter(|line| line.contains(": warning") || line.starts_with("warning:"))
        .filter(|line| !line.contains("generated"))
        .count();
    let mut summary = json!({
        "command": format!("cargo {}", args.join(" ")),
        "success": run.success,
        "status": run.status,
        "seconds": (run.seconds * 10.0).round() / 10.0,
        "errors": errors,
        "warnings": warnings,
        "tail": tail(&run.output, 40),
    });
    if test {
        let results: Vec<&str> = lines
            .iter()
            .copied()
            .filter(|line| line.trim_start().starts_with("test result:"))
            .collect();
        let failed: Vec<&str> = lines
            .iter()
            .filter_map(|line| {
                let line = line.trim();
                line.strip_prefix("test ")?.strip_suffix(" ... FAILED")
            })
            .collect();
        let count = |word: &str| -> u64 {
            results
                .iter()
                .filter_map(|line| {
                    let before = line.split(&format!(" {word}")).next()?;
                    before.rsplit([' ', ';']).next()?.parse::<u64>().ok()
                })
                .sum()
        };
        summary["results"] = json!(results);
        summary["passed"] = json!(count("passed"));
        summary["failed"] = json!(count("failed"));
        summary["failures"] = json!(failed);
    }
    summary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_cargo_test_output() {
        let output = "\
   Compiling framework3d v0.3.0
src/ai/tools.rs:10:5: warning: unused import
warning: `framework3d` (bin \"framework3d\" test) generated 1 warning
running 3 tests
test a::works ... ok
test b::breaks ... FAILED
test c::works ... ok
test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
error: test failed, to rerun pass `--bin framework3d`";
        let run = Run {
            success: false,
            status: "exit code 101".into(),
            output: output.into(),
            seconds: 1.23,
        };
        let summary = summarize_cargo(&["test".into()], &run, true);
        assert_eq!(summary["passed"], 2);
        assert_eq!(summary["failed"], 1);
        assert_eq!(summary["failures"], json!(["b::breaks"]));
        assert_eq!(summary["warnings"], 1);
        assert_eq!(summary["errors"].as_array().unwrap().len(), 1);
        assert_eq!(summary["seconds"], 1.2);
    }
}
