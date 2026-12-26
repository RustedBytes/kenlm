# AGENTS.md

Guidance for AI agents and automation working in this repository.

## Project Overview

This repository is a Rust workspace that implements KenLM runtime behavior,
command-line tools, estimation/filtering utilities, and Python bindings.

Workspace crates:

- `crates/kenlm`: the published entry point, which re-exports the library crates
  behind Cargo features. It has no code of its own.
- `crates/kenlm-core`: core ARPA loading, scoring, vocabulary, binary format
  recognition/loading/writing, and model APIs.
- `crates/kenlm-build`: n-gram counting and language-model estimation support
  used by `lmplz`.
- `crates/kenlm-filter`: ARPA, raw vocabulary, and phrase-table filtering.
- `crates/kenlm-interpolate`: model interpolation and KenLM intermediate file
  support.
- `crates/kenlm-cli`: command-line entry points such as `query`, `lmplz`,
  `build_binary`, `filter`, and `interpolate`.
- `crates/kenlm-python`: PyO3 extension module exposed as Python package
  `kenlm`.

The `lm/` directory contains test fixtures. Treat these files as compatibility
fixtures, not generated scratch data.

## Repository Rules

- Preserve the existing Rust 2024 style and keep changes scoped to the relevant
  crate.
- Do not rewrite test fixtures under `lm/` unless the behavior change explicitly
  requires fixture updates.
- Keep generated artifacts out of version control: `target/`, `.venv/`,
  `.pytest_cache/`, `dist/`, wheels, shared libraries, and temporary model
  outputs should remain untracked.
- Prefer structured parsing and typed APIs for ARPA, binary, and intermediate
  formats. Avoid ad hoc string manipulation for format-sensitive behavior.
- Keep public error paths explicit through `KenlmError` or the local crate error
  type. Avoid adding `unwrap`/`expect` in library code except where invariants
  are already proven and documented by nearby code.
- Use temporary directories for tests that write files, and clean them up.

## Common Commands

Run these from the repository root.

```bash
cargo fmt --all -- --check
cargo test --workspace
```

Useful focused commands:

```bash
cargo test -p kenlm-core
cargo test -p kenlm-cli --test cli_regression
cargo test -p kenlm-filter
cargo test -p kenlm-interpolate
cargo build -p kenlm-python
```

For Python bindings:

```bash
maturin develop
python -m pytest crates/kenlm-python/tests
```

If using the checked-in `uv.lock`, prefer:

```bash
uv run maturin develop
uv run pytest crates/kenlm-python/tests
```

Before submitting broad changes, also run:

```bash
cargo clippy --workspace --all-targets -- -D warnings
```

## Build And Runtime Notes

- The Python package name and import name are both `kenlm`.
- `pyproject.toml` points maturin at
  `crates/kenlm-python/Cargo.toml`.
- Every file in `crates/kenlm-cli/src/bin/` is a CLI binary; run them with
  `cargo run -p kenlm-cli --bin <name> -- ...`.
- Tests depend on fixtures such as `lm/test.arpa`, `lm/test_nounk.arpa`, and
  `lm/common/test_data`.
- Python parity tests can import an installed `kenlm` module, or fall back to
  `target/debug/libkenlm.so` / `target/release/libkenlm.so` after building
  `kenlm-python`.

## Testing Expectations

- Add or update Rust unit tests for library behavior in the affected crate.
- Add CLI regression coverage in `crates/kenlm-cli/tests/cli_regression.rs`
  when flags, stdout/stderr, exit behavior, or file outputs change.
- Add Python parity tests in `crates/kenlm-python/tests/` when the PyO3 API or
  Python-visible behavior changes.
- For binary format work, include tests that verify metadata/layout recognition
  and scoring parity against ARPA fixtures where practical.
- For estimation, filtering, and interpolation changes, prefer compact fixture
  inputs embedded in tests over adding large corpus files.

## Code Style

- Keep APIs small and explicit. Favor clear data structures over global state.
- Preserve deterministic output ordering where users or tests compare ARPA,
  intermediate, vocabulary, or CLI output text.
- Be careful with floating-point comparisons. Tests should use tolerances for
  scores, probabilities, discounts, and perplexity.
- Keep command-line behavior stable: flags, default modes, stdin/stdout usage,
  and stderr diagnostics are part of the user-facing surface.
- Avoid hidden platform assumptions. Binary parsing and serialization must be
  explicit about endianness, alignment, record sizes, and offsets.
- Keep comments focused on non-obvious format details, invariants, and
  compatibility behavior.

## Documentation

- The library crates warn about missing docs. Document errors in an `# Errors`
  section and prefer examples that run as doctests.
- Each published crate has its own `README.md`, which crates.io shows.
- Low-level parts of the binary formats belong to `kenlm_core::format`, not to the
  crate root.

## Dependency Guidance

- Do not add dependencies for small parsing or formatting tasks that the
  standard library or existing crates can handle.
- If a new dependency is justified, add it to the narrowest crate that needs it
  and update `Cargo.lock`.
- Versions live in `[workspace.dependencies]` of the root `Cargo.toml`; crates refer
  to them with `workspace = true`.
- Keep Python build dependencies in `pyproject.toml`; do not vendor Python
  packages or generated extension artifacts.

## Compatibility Priorities

- Preserve compatibility with KenLM ARPA semantics and binary model behavior
  already covered by tests.
- Match established CLI behavior in `README.md` examples.
- Keep Python behavior aligned with the Rust model implementation and the
  parity tests.
- When changing scoring, OOV handling, BOS/EOS behavior, smoothing,
  interpolation, or binary loading, run targeted tests plus the full workspace
  test suite.
