# Contributing to `assize`

Contributions are welcome! `assize` maintains strict determinism, zero `unsafe` code, and zero runtime network/async dependencies in the core Rust crate.

## Local Verification Gates

Run all six checks before opening a pull request:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./.venv/bin/maturin develop --manifest-path crates/assize-py/Cargo.toml
./.venv/bin/pytest tests/
./.venv/bin/python benchmarks/bench_cost_frontier.py
```

## Engineering Rules

1. `#![forbid(unsafe_code)]` must remain enabled in `crates/assize`.
2. `crates/assize` must carry zero Python/`pyo3` dependencies so Rust consumers stay minimal.
3. Any stochastic operation must accept an explicit `u64` seed via pure-Rust `SplitMix64` — never read OS entropy or wall-clock time in core logic.
4. All invalid inputs (`NaN`, `Inf`, out-of-range probabilities, non-positive costs) must return typed `AssizeError` variants mapped to Python `ValueError`.
