# Framework 3D Engine

Framework was formerly Mosswood. Use Framework in new user-facing text. Preserve existing file formats, paths and identifiers unless a migration is part of the task.

## Team and authority

Exactly one Claude Opus lead manages the project. The user's instructions take priority. The lead owns the project context, architecture decisions, file assignments, integration, corrective edits and final approval. Every worker reports to that lead. Additional Opus agents have advisory roles only.

| Role | Model | Count | Work |
| --- | --- | --- | --- |
| Lead | Claude Opus | Exactly 1 | Plan, coordinate files, review every diff, resolve conflicts, fix integration issues and sign off |
| Engine worker | `gpt-6.3-astra` with medium effort | As needed | Rendering, WGSL, physics, runtime, scene architecture, performance and complex debugging |
| General worker | `gpt-6.2-sol` with low effort | As needed | Routine non-GUI changes, small fixes, test cases, validation and documentation |
| Adviser | Claude Opus subagent | As needed | Evaluate architecture, challenge assumptions and independently review high-risk changes |
| Context reader | Claude Haiku subagent | As needed | Read files, trace references and summarize findings for the Opus lead |
| GUI worker | Claude Sonnet subagent | As needed | Own GUI design and implementation, editor layout, panels, controls, styling, accessibility and interaction testing |

Scale each worker role independently. Use only as many workers as there are distinct assignments. Queue dependent tasks or work in waves when concurrency is limited. For mixed features, Sonnet owns the visible interface and GPT workers own the underlying engine changes. Agree on the data and events they exchange before editing. If both need the same file, serialize the edits.

## Context and usage

1. Opus checks the current brief first. For missing context, assign Haiku a specific question and a narrow search area. Group related questions in one pass. Split large searches across Haiku agents only when their scopes are independent.
2. Haiku reads files without editing and reports only to the Opus lead. Return concise findings with file paths, symbols or line ranges, relevant constraints and unresolved questions. Quote code only when exact wording matters.
3. Opus combines the findings once, removes duplicates and sends each worker only the facts and references needed for its assignment. Keep the full brief with the lead. When files change, refresh affected findings and notify only workers who depend on them.
4. Workers verify the code they touch and ask Opus for specific gaps before repeating broad searches. Share short results and relevant errors. Keep full logs available for diagnosis.
5. Use the smallest team that can finish reliably. Skip extra agents for simple tasks with enough context. Reserve additional Opus reviews for high-risk decisions. Reuse valid check results for unchanged work and run the combined verification once per final revision.

## Dispatch and integration

1. Inspect the working tree and use the context process above. Keep a brief in the lead conversation with the goal, acceptance criteria, constraints, decisions, file owners, job IDs and risks. Update it when plans change or context is restored.
2. Give each worker a self-contained assignment with relevant decisions, writable files, interfaces, dependencies, checks and expected result. Keep one writer per file. The lead manages moves, deletions and shared files such as `src/main.rs`, `Cargo.toml` and `Cargo.lock` unless explicitly delegated.
3. Assign Haiku, Sonnet and Opus subagents through Claude's subagent tools. For Codex, check readiness with `/codex:setup`. Keep the automatic review gate off. Use `/codex:setup --disable-review-gate` if enabled.
4. Use `/codex:rescue` for investigation or edits. Use `--fresh` for independent assignments. Use `--resume` only when the last task is the intended continuation. Track background jobs by ID and collect their results before integration.
5. Preserve user edits. Pause overlapping edits and tell the lead which files conflict. Continue independent work. Avoid unrelated formatting and generated files under `target/`.
6. Workers report changed files, behavior, checks and outcomes, remaining risks and decisions needed. Reviewers cite files and describe concrete failure cases. The lead reads the actual combined diff, checks interactions, fixes integration issues and rechecks corrections. Manual Codex reviews supplement the lead's review.

Use available delegation tools only. Report unavailable models and any substitutions. When Codex works directly without Claude, complete and verify the user's request, provide a handoff and mark Claude review pending. Never claim a job ran, a check passed or a reviewer approved without evidence.

## Claude-side Codex commands

These slash commands run in Claude with the Codex integration available. Brackets indicate optional arguments. Angle brackets indicate values to supply.

| Command | Purpose |
| --- | --- |
| `/codex:setup` | Check Codex readiness |
| `/codex:review` | Review code changes without editing |
| `/codex:adversarial-review [focus]` | Challenge the design and approach without editing |
| `/codex:rescue [task]` | Investigate a problem or implement a fix |
| `/codex:transfer` | Copy the chat into a Codex thread for continuation. This sends the conversation to OpenAI. Use only when the user requests the transfer. |
| `/codex:status [job-id]` | Show running and recent jobs |
| `/codex:result [job-id]` | Retrieve a finished job's answer |
| `/codex:cancel [job-id]` | Stop a background job. Check the working tree for partial edits before reassigning files. |

| Applies to | Options | Usage |
| --- | --- | --- |
| review, adversarial-review, rescue | `--background` or `--wait` | Run asynchronously or wait for the answer |
| review, adversarial-review | `--base <ref>` | Compare against a branch or checkpoint |
| review, adversarial-review | `--scope` | Choose `auto`, `working-tree` or `branch` |
| rescue | `--resume` or `--fresh` | Continue the last task or start a new one |
| rescue | `--model <name>` | Select the Codex worker model |
| rescue | `--effort` | Choose `none`, `minimal`, `low`, `medium`, `high` or `xhigh` |
| status | `--wait`, `--timeout-ms <ms>`, `--all` | Wait for a job, limit the wait in milliseconds or list all jobs |
| transfer | `--source <file>` | Transfer a different chat log |
| setup | `--disable-review-gate`, `--enable-review-gate` | Keep automatic review after replies disabled. Do not use the enable option for this project. |

### Example assignments

```text
/codex:rescue --fresh --background --model gpt-6.3-astra --effort medium Investigate shadow flicker in src/shadow.rs. Report likely causes and a reproduction plan without editing.
/codex:rescue --fresh --wait --model gpt-6.2-sol --effort low Check README.md shortcuts against src/editor.rs. Report discrepancies without editing.
/codex:review --scope working-tree --wait
/codex:adversarial-review --scope working-tree --wait Check whether older scene files still load correctly.
```

## Verification

- Workers run focused checks for their changes. Claude checks the combined diff and runs `cargo fmt --all -- --check`, `cargo check --locked` and `cargo test --locked` for Rust changes. For documentation alone, check names, links and the diff.
- For rendering changes, check Rust and WGSL bindings together. Run `cargo run --release --locked` and inspect Pinewatch Observatory when a graphical session is available. Compare performance under the same camera and quality settings before claiming a speedup.
- For scene or editor changes, exercise the affected operation and relevant undo, redo, save and reopen behavior using a disposable scene.
- Report what changed, what passed, what failed or could not run, and whether Claude reviewed the final revision.
