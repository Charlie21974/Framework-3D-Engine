# Contributing

Bug reports, documentation fixes and code are welcome.

## Reporting a bug

Open an issue with what you did, what you expected and what happened. Include your GPU, driver version and operating system. For rendering problems, add a screenshot.

## Changing code

1. Install stable Rust and, on Windows, the MSVC C++ build tools.
2. Create a branch and keep the change focused.
3. Run the checks:

   ```powershell
   cargo fmt --all -- --check
   cargo clippy --all-targets --locked
   cargo test --locked
   ```

4. For rendering or editor changes, try them in the running app and say what you checked.
5. Update the matching page in `docs/` and open a pull request.

The [roadmap](docs/ROADMAP.md) lists planned work. Open an issue before starting a large feature.

## Assets

Only add assets whose license allows redistribution, preferably CC0. Record the author, source and license next to them.

## License

Contributions are accepted under the project's [Apache 2.0 license](LICENSE).
