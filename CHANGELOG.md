# Changelog

All notable changes to `chow` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-02

### Added
- `LadderPolicy::evaluate_frontier_in_environment` (Rust and Python, plus optional `environment_tiers` argument on Python `evaluate_frontier`): evaluates realized verification spend, exploit loss, and net utility when routing uses `self` (the policy's believed tier rates and costs) while verification signals and costs are realized under `environment_tiers` (the true environment parameters). Bit-for-bit identical to `evaluate_frontier_with_cutoff` when `environment_tiers` matches `self.tiers()`. Unblocks `scalepan` Q16 (`benchmarks/SCENARIO.md` section 17) without approximating believed-versus-true rate separation.
- Default `credibility = 0.95` on Python `TierCalibrator(...)` constructor (`Beta(1, 1)` prior).

### Changed
- Upgraded Python bindings (`chow-py`) from `pyo3 0.24` to `pyo3 0.30.1` (`abi3-py39`).
- `Regime`'s `Display` implementation now delegates to `Formatter::pad` so width/alignment specifiers (`{:<10}`) format cleanly.

## [0.4.0] - 2026-12-01

### Added
- `TierCalibrator`: online Beta-Binomial posteriors on each
  tier's `fn_rate` and `fp_rate` from audited outcomes. Bad
  items update the false-negative posterior and good items
  the false-positive posterior. Rates are read as
  conservative upper credible bounds, the posterior quantile
  at the calibrator's credibility level (default prior
  `Beta(1, 1)`, custom priors supported), computed with a
  Lanczos log-gamma and a continued-fraction incomplete beta
  inverted by bisection. `apply_to` rebuilds a `LadderPolicy`
  with every known tier's rates replaced by its bounds.
  Snapshots use the binary `TC01` format with a
  10,000-mutation fuzz. Python binding `TierCalibrator` with
  the same surface.
- `CapacitySolver`: the stateful, warm-started form of
  `with_capacity_shadow_prices`, which is now a thin wrapper
  over a cold solve and returns identical results. The solver
  keeps the surcharge vector and each capped tier's last
  bisection bracket between `solve` calls. A warm solve first
  probes whether the fixed point still sits inside the
  cached bracket extended by a standoff of 4% of the
  surcharge plus 0.05, and re-bisects only the bracket the
  drift escaped, expanding or descending geometrically. The
  warm contract is feasibility with bounded conservatism:
  returned rates always respect the caps, surcharges never
  undershoot a cold re-solve, and they overshoot it by at
  most the standoff. `evaluations()` counts candidate
  evaluations (one candidate policy build plus one rate
  integration each) and `reset()` restores cold behaviour.
  On the rolling-window stream in
  `benchmarks/bench_capacity_stream.py` (400 posteriors, 5%
  turnover per step, centre drift +0.006, 30 steps, caps
  judge_panel 0.45 and human_audit 0.20) the warm solver
  uses 253 evaluations against the cold solve's 2,850
  (11.3x fewer) and 4.51 ms against 101.95 ms of wall time
  (min of 3). The evaluation counts reproduce exactly
  between the Rust oracle test and the Python bench, whose
  streams are identical. Record in
  `benchmarks/results/stream_latest.json`.
- Oracles: `crates/chow/tests/phase2_calibrator_solver.rs`
  (9 tests) checks beta quantiles against closed forms
  (uniform, `Beta(2, 1)`, `Beta(1, 2)`, symmetric medians),
  posterior learning on a 40,000-outcome known-rate stream,
  `apply_to` bound substitution, the calibrator snapshot
  roundtrip and fuzz, warm-versus-cold agreement on a
  rolling stream under the warm contract above, the
  tenfold evaluation floor, reset semantics, joint
  infeasibility errors on both paths, and solver validation.
  Two test-scenario findings are recorded there in comments:
  tight cap pairs can be jointly infeasible where each cap
  is feasible alone (judge 0.35 with human 0.12 has a joint
  minimum judge rate of 0.355 on the test batch), which the
  pre-0.4.0 cold solve also reports, and the stream model is
  a rolling window because independent batches make the
  fixed point jump by sampling noise rather than drift.
  Test counts: **30 Rust test functions** (5 unit + 25
  integration) plus 1 doc test, **14 Python test functions**
  (22 pytest cases with parametrization). This slice adds
  the 15 Rust and 2 Python functions above.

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

### Fixed
- Review-pass fixes on the new surfaces (checkpoint rule,
  three reviews): the warm bisection loop now stops when
  the bracket reaches f64 resolution (at fixed points above
  about 2.3e11 one ulp exceeds the bracket tolerance and
  the loop previously never terminated); `CapacitySolver`
  solves are transactional, restoring surcharges, brackets,
  and warm/cold state on any error so an infeasible batch
  cannot poison later solves; `TierCalibrator` serde
  restores validate through a `try_from` shadow (credibility
  range, prior validity, events at most trials) instead of
  the bare derive; the `TC01` parser checks the tier-id
  length in u64 space before casting (a crafted length near
  `u64::MAX` previously overflowed the bounds arithmetic);
  recorded-outcome increments saturate at the u64 ceiling
  instead of overflowing; priors above 1e15 are rejected
  (their quantile intermediates overflow and collapsed the
  bound toward zero); an empty batch is documented and
  pinned as a no-op that returns the standing surcharges.
### Changed
- Error precedence in the capacity solve: `CapacitySolver::new`
  validates the caps at construction, so
  `with_capacity_shadow_prices` now reports an invalid cap
  before an invalid posterior where 0.3.0 reported the
  posterior first. The error variants and their conditions
  are unchanged, only the order for input that is invalid
  in both ways at once.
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
