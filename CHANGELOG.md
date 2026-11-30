# Changelog

All notable changes to `chow` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Phase 1 correctness hardening (brief §5, gates G1–G4):
  `crates/chow/tests/phase1_oracles.rs` (10 tests) checks the
  single-shot frontier against an independent grid argmax —
  abstain, trust, and each tier's branch-best Bayes value — on
  10,000 random ladders; interval tiling and `decide` agreement
  including the spot-audit closed form; Bellman cascade
  dominance over the single-shot frontier, exact equality for
  a one-tier ladder, tier-append monotonicity, and the cascade
  recursion reproduced through suffix policies; capacity
  shadow prices (rates hold, surcharges non-negative and
  minimal in the discrete-regime sense — any strictly smaller
  surcharge violates the cap, since routing rates jump
  discontinuously in the surcharge); Bayes posterior closed
  forms and commutativity; `evaluate_frontier` accounting
  identities; and a 10,000-mutation `from_bytes` fuzz.
  Test counts: **15 Rust** (5 unit + 10 integration),
  **12 Python**.

### Changed
- Renamed from `assize` to `chow` (David's ruling, 2026-11-28): the old
  PyPI name was taken by an unrelated package. Full rename of the repo,
  crates (`chow`, `chow-py`), Python package and module (`chow._chow`),
  and the public error type (`AssizeError` is now `ChowError`).
  Scientific literature terms are unchanged. Binary snapshot magic
  bytes are unchanged, so `from_bytes` snapshots remain compatible.

## [0.3.0] - 2026-11-28

### Added
- Reviewer-capacity Lagrangian dual shadow pricing (`LadderPolicy::expected_tier_rates`, `LadderPolicy::with_capacity_shadow_prices`) computing minimal non-negative shadow surcharges $c_k^{\text{eff}} = c_k + \mu_k$ so human and frontier-LLM audit queues respect finite throughput caps $R_{\max, k}$.

## [0.2.0] - 2026-11-27

### Added
- Exact Smallwood–Sondik dynamic Bellman multi-stage cascade solver (`decide_cascade`, `cascade_thresholds`, `update_posterior`) for sequential multi-tier escalation.
- Mookherjee–Png (1989) endogenous Stackelberg deterrence audit probability (`stackelberg_audit_rate`).
- Vectorized `decide_batch` with Python GIL release (`py.allow_threads`), Neumaier compensated frontier summation, and deterministic binary snapshots (`to_bytes` / `from_bytes` + `pickle` support).
- Precomputed CHT envelope dispatch reducing single-decision latency from $O(K)$ linear scan to zero-allocation $O(\log K)$ binary search.

## [0.1.0] - 2026-11-27

### Added
- Pure-Rust `chow` crate (`#![forbid(unsafe_code)]`) implementing Bayes-optimal costly state verification ladders (`VerificationTier`, `LadderPolicy`).
- Exact analytical convex-hull upper-envelope threshold solver (`LadderPolicy::thresholds -> PolicyFrontier`) recovering exact piecewise-linear regime intervals and Chow cutoffs.
- Adversarial randomized spot-audit scheduler (`SpotAudit`) keyed on deterministic `SplitMix64` seeds in the `Trust` regime.
- Comparative counterfactual simulator (`evaluate_frontier`) against static cutoffs and verify-all baselines.
- Zero-overhead `PyO3` (`abi3-py39`) Python package with complete PEP 484 `.pyi` type stubs and `py.typed` marker.
