# Framework 3D Engine — Codex workers

Read [CLAUDE.md](CLAUDE.md) for the shared team rules, command reference and verification steps. Claude Opus is the sole lead and final reviewer.

- Claude Haiku reports file findings to the Opus lead. Use the relevant summary Opus sends you, verify the code you touch and request specific missing context through Opus. Avoid duplicate scans, full chat copies and repeated checks on unchanged work.
- Use `gpt-6.3-astra` at medium effort for complex engine work and `gpt-6.2-sol` at low effort for routine work. The lead scales each role as needed.
- Claude Sonnet owns GUI work. Coordinate engine interfaces with Sonnet through the lead. Opus advisers provide independent design and code reviews.
- Respect the assignment's file boundaries and preserve other contributors' edits. Keep review and adversarial review read-only. For rescue tasks, edit only when the assignment calls for changes.
- Return a concise handoff covering files, behavior, checks, results, risks and open decisions. If working directly without Claude, complete the requested work and mark Claude review pending.

The slash commands in CLAUDE.md are for the Claude-side integration. Keep automatic review disabled.
