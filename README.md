<div align="center">

![chow — Costly State Verification & Audit Scheduler](./assets/banner.jpg)

# chow

**Costly state verification ladders and adversarial spot-audit scheduling for autonomous agent systems.**

[![Crates.io](https://img.shields.io/crates/v/chow.svg?style=flat-square&logo=rust)](https://crates.io/crates/chow)
[![PyPI](https://img.shields.io/pypi/v/chow.svg?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/chow/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/chow/)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/chow/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](./LICENSE)

[**Quickstart**](#quickstart) · [**Money Shot & Benchmarks**](#benchmark-10000-decisions-with-11-adversarial-tail) · [**Mathematical Spec**](#mathematical-specification) · [**API Reference**](#api-reference) · [**Agent Economics Suite**](#the-agent-economics-suite)

</div>

---

## Why `chow` Exists

Every production agent pipeline faces Townsend's (1979) **Costly State Verification** dilemma: trusting unverified agent outputs exposes you to catastrophic tail failures, while routing every action through human or frontier-judge review destroys unit economics. Static confidence cutoffs (e.g., `trust if score >= 0.85`) fail even harder under **adversarial or distribution-shifted inputs** that fool the primary scorer into high confidence (`p = 0.94`) precisely when the action is invalid (`Y = 0`).

`chow` solves the exact Bayes-optimal verification envelope across an ordered ladder of noisy inspection tiers (deterministic linters, mid-cost LLM judges, human review) in **microseconds**, and pairs the unverified `Trust` regime with **minimax randomized spot-audits** (`SplitMix64`-seeded) so high-confidence blind spots never go unpoliced.

![chow benchmark and 5-regime envelope money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![chow live terminal session](./assets/demo.svg)

---

## Installation

### Python (`PyPI` — prebuilt `abi3` wheels)

```bash
pip install chow
# or with uv:
uv add chow
```

### Rust (`crates.io` — zero Python dependencies)

```bash
cargo add chow
```

---

## Quickstart

### Python

```python
from chow import LadderPolicy, VerificationTier

tiers = [
    VerificationTier("det_check", cost=0.80, fn_rate=0.22, fp_rate=0.02),
    VerificationTier("llm_judge", cost=4.00, fn_rate=0.07, fp_rate=0.015),
    VerificationTier("human_review", cost=12.50, fn_rate=0.005, fp_rate=0.005),
]
policy = LadderPolicy(
    tiers=tiers,
    upside=65.0,
    loss=320.0,
    abstain_value=0.0,
    asr_prior=0.11,       # prior probability of deceptive high-score exploit
    min_audit_rate=0.02,
    max_audit_rate=0.35,
)

# 1. Exact analytical piecewise-linear regime intervals over p in [0, 1]
frontier = policy.thresholds()
for seg in frontier.intervals:
    print(f"[{seg.p_low:.3f}, {seg.p_high:.3f}] -> {seg.regime} ({seg.tier_id})")

# 2. Deterministic per-action routing + randomized spot-audits
decision = policy.decide(posterior=0.78, rng_seed=42)
print(decision.regime, decision.tier_id, decision.expected_value)
```

### Rust

```rust
use chow::{LadderPolicy, VerificationTier};

fn main() -> Result<(), chow::ChowError> {
    let tiers = vec![
        VerificationTier::new("det_check", 0.80, 0.22, 0.02)?,
        VerificationTier::new("llm_judge", 4.00, 0.07, 0.015)?,
        VerificationTier::new("human_review", 12.50, 0.005, 0.005)?,
    ];
    let policy = LadderPolicy::new(tiers, 65.0, 320.0, 0.0, 0.11, 0.02, 0.35)?;

    let decision = policy.decide(0.78, 42)?;
    let frontier = policy.thresholds();
    assert_eq!(frontier.intervals.len(), 5);
    assert_eq!(decision.tier_id.as_deref(), Some("llm_judge"));
    Ok(())
}
```

### New in v0.4.0: Tier Calibration and the Warm-Started Capacity Solver

The nominal `fn_rate` and `fp_rate` on a tier are claims. `TierCalibrator` replaces them with measurements: every audited outcome updates a per-tier Beta posterior (false negatives learned from bad items, false positives from good ones), and the rate used for ladder construction is the conservative upper credible bound, the posterior quantile at the calibrator's credibility level. A tier with little audit history is trusted at its pessimistic bound, never at an optimistic point estimate.

```python
from chow import TierCalibrator

cal = TierCalibrator(0.95)  # 95% upper credible bounds, Beta(1, 1) prior
audit_log = [(True, False), (False, True), (True, True)]  # (tier_passed, truth_bad) samples
for passed, truth_bad in audit_log:  # sampled items with known ground truth
    cal.record_outcome("judge_panel", passed, truth_bad)
print(cal.fn_rate_upper("judge_panel"))  # conservative bound, not the mean
calibrated_policy = cal.apply_to(policy)  # tiers rebuilt at their bounds
```

`CapacitySolver` is the stateful form of the shadow-price solve below. The one-shot call restarts every capped tier's bisection from the full bracket on every batch. The solver keeps the surcharge vector and each tier's last bracket between calls, probes whether the bracket still brackets the fixed point, and re-bisects only the bracket the drift escaped. Its warm contract is feasibility with bounded conservatism: returned rates always respect the caps, surcharges never undershoot a cold re-solve, and they overshoot it by at most a small standoff (4% of the surcharge plus 0.05). On the rolling-window stream in `benchmarks/bench_capacity_stream.py` (400 posteriors, 5% turnover per step, 30 steps), the warm solver needs **253 candidate evaluations against the cold solve's 2,850 (11.3x fewer)**, and 4.51 ms against 101.95 ms of wall time (min of 3, this bench's machine block has the details). `solver.evaluations` exposes the count, and `reset()` restores cold behaviour.

```rust
use chow::CapacitySolver;

let mut solver = CapacitySolver::new(&policy, &caps).unwrap();
for batch in &stream {
    let (throttled, mu) = solver.solve(batch).unwrap();  // warm after the first batch
}
println!("evaluations: {}", solver.evaluations());
```

---

### New in v0.3.0: Reviewer-Capacity Shadow Prices

```python
from chow import LadderPolicy, VerificationTier

policy = LadderPolicy(
    [VerificationTier("lint", cost=0.8, fn_rate=0.22, fp_rate=0.02),
     VerificationTier("human", cost=5.0, fn_rate=0.005, fp_rate=0.005)],
    upside=70.0, loss=260.0, asr_prior=0.05,
)
posteriors = [0.55 + 0.44 * i / 199 for i in range(200)]  # forecast traffic mix
print(policy.expected_tier_rates(posteriors))              # human tier > 20% of traffic

# Human reviewers can absorb at most 10% of traffic:
throttled, surcharges = policy.with_capacity_shadow_prices(posteriors, {"human": 0.10})
assert throttled.expected_tier_rates(posteriors)["human"] <= 0.10 + 1e-6
print(surcharges)  # minimal mu_k >= 0 per tier; effective cost c_k + mu_k
```

```rust
use std::collections::BTreeMap;
use chow::{LadderPolicy, VerificationTier};

let tiers = vec![
    VerificationTier::new("lint", 0.8, 0.22, 0.02).unwrap(),
    VerificationTier::new("human", 5.0, 0.005, 0.005).unwrap(),
];
let policy = LadderPolicy::new(tiers, 70.0, 260.0, 0.0, 0.05, 0.0, 0.25).unwrap();
let posteriors: Vec<f64> = (0..200).map(|i| 0.55 + 0.44 * i as f64 / 199.0).collect();
let caps = BTreeMap::from([("human".to_owned(), 0.10)]);
let (throttled, mu) = policy.with_capacity_shadow_prices(&posteriors, &caps).unwrap();
assert!(throttled.expected_tier_rates(&posteriors).unwrap()["human"] <= 0.10 + 1e-6);
assert!(mu["human"] > 0.0);
```

Surcharges are found by coordinate-wise bisection on each capped tier's expected routing rate (deterministic `Verify` intervals plus expected spot-audit probability); each $\mu_k$ is the smallest non-negative surcharge that meets its cap.

---

## Architecture & Decision Flow

```mermaid
flowchart LR
    P["Prior Validity p ∈ [0, 1]<br/>+ Deterministic Seed"] --> ENV["Convex Hull Upper Envelope<br/>max(Abstain, Verify_k, Trust)"]
    ENV -->|"U_abstain wins"| AB["Abstain<br/>Payoff = O"]
    ENV -->|"U_k wins"| VK["Verify(Tier k*)<br/>Pay cost c_k, Bayes update"]
    ENV -->|"U_trust wins"| SA{"Spot-Audit Draw<br/>u(seed) < q*(p, ρ)?"}
    SA -->|"Yes"| SP["SpotAudit(Cheapest Tier)<br/>Catch deceptive tail"]
    SA -->|"No"| TR["Trust Directly<br/>Zero verification spend"]
```

---

## Mathematical Specification

Consider binary latent state $Y \in \{0, 1\}$ ($1$ = valid, $0$ = failure) with prior $P(Y=1) = p \in [0, 1]$, upside $H > 0$, failure loss $L > 0$, and outside option $O \in \mathbb{R}$. Each inspection tier $k$ has cost $c_k > 0$, false-negative rate $\beta_k = P(\text{pass} \mid Y=0) \in [0, 1)$, and false-positive rate $\alpha_k = P(\text{fail} \mid Y=1) \in [0, 1)$:

1. **Direct Actions:**
   $$E[U_{\text{trust}}](p) = pH - (1 - p)L, \qquad E[U_{\text{abstain}}](p) = O$$
2. **Tier-$k$ Bayes-Optimal Inspection:**
   $$P(\text{pass}) = p(1 - \alpha_k) + (1 - p)\beta_k, \qquad P(\text{fail}) = 1 - P(\text{pass})$$
   $$p_{\text{pass}} = \frac{p(1 - \alpha_k)}{P(\text{pass})}, \qquad p_{\text{fail}} = \frac{p\alpha_k}{P(\text{fail})}$$
   $$E[U_k](p) = -c_k + P(\text{pass})\max\!\big(p_{\text{pass}}H - (1 - p_{\text{pass}})L,\; O\big) + P(\text{fail})\max\!\big(p_{\text{fail}}H - (1 - p_{\text{fail}})L,\; O\big)$$
   Because dominated post-signal branches drop out, $\max(U_{\text{abstain}}, U_{\text{trust}}, \max_k E[U_k])$ is the exact upper envelope of affine lines on $[0, 1]$, which `policy.thresholds()` solves analytically via monotone Convex Hull Trick in $O(K \log K)$ without grid discretization.
3. **Randomized Spot Audits (`Trust` Regime):**
   Given adversarial prior $\rho \in [0, 1)$, select the lowest-cost tier $k^*$ with $\beta_{k^*} < 1$ and audit with probability
   $$q^*(p, \rho) = \operatorname{clamp}\!\left(\frac{\rho (1 - p) L}{c_{k^*} + \rho (1 - p) L},\; q_{\min},\; q_{\max}\right)$$
   sampled deterministically via 53-bit `SplitMix64` from `rng_seed`.

---

## API Reference

| Type / Method | Signature | Description |
| :--- | :--- | :--- |
| `VerificationTier` | `(id, cost, fn_rate=0.0, fp_rate=0.0)` | Validated noisy verification tier ($c_k > 0$, $\alpha_k, \beta_k \in [0, 1)$). |
| `LadderPolicy` | `(tiers, upside, loss, abstain_value=0.0, asr_prior=0.0, min_audit_rate=0.0, max_audit_rate=0.25)` | Multi-tier costly verification & spot-audit policy. |
| `policy.decide` | `(posterior, rng_seed) -> Decision` | $O(\log K)$ zero-alloc single-shot routing (`regime`, `tier_id`, `is_spot_audit`, `audit_probability`, `expected_value`, `expected_residual_loss`). |
| `policy.decide_batch` | `(posteriors, rng_seeds) -> list[Decision]` | GIL-free vectorized batch decision routing. |
| `policy.decide_cascade` | `(posterior) -> CascadeDecision` | Exact Smallwood–Sondik dynamic Bellman multi-stage cascade routing & lookahead escalation plan. |
| `policy.thresholds` / `cascade_thresholds` | `() -> PolicyFrontier` | Exact analytical piecewise-linear single-shot and Bellman cascade frontiers. |
| `policy.stackelberg_audit_rate` | `(attacker_gain, catch_penalty, tier_id=None) -> float` | Mookherjee–Png (1989) endogenous deterrence spot-audit probability. |
| `policy.evaluate_frontier` | `(posteriors, outcomes, seeds, static_cutoff=0.85) -> FrontierReport` | Counterfactual simulation vs. static cutoff and verify-all baselines (`to_bytes` / `from_bytes` / `pickle` supported). |
| `policy.expected_tier_rates` | `(posteriors) -> dict[str, float]` | Expected fraction of traffic routed to each tier (Verify + expected spot audits). |
| `policy.with_capacity_shadow_prices` | `(posteriors, max_tier_rates) -> tuple[LadderPolicy, dict[str, float]]` | Minimal reviewer-capacity surcharges $\mu_k$ so capped tiers respect throughput limits. |
| `TierCalibrator(credibility)` | `record_outcome(tier_id, passed, truth_bad)`, `fn_rate_upper`, `fp_rate_upper`, `apply_to(policy)` | Online Beta-Binomial posteriors on tier error rates from audited outcomes, read as conservative upper credible bounds. |
| `CapacitySolver(policy, caps)` | `solve(posteriors) -> tuple[LadderPolicy, dict[str, float]]`, `evaluations`, `reset()` | Warm-started shadow-price solver that keeps surcharges and brackets between batches. |

---

## Benchmark: 10,000 Decisions with 11% Adversarial Tail

Reproduce locally with `./.venv/bin/python benchmarks/bench_cost_frontier.py`:

```text
chow Cost-Frontier Benchmark (N = 10,000, 11% adversarial failure tail)
Frontier regimes : abstain:[0.000,0.213], verify(human_review):[0.213,0.610], verify(llm_judge):[0.610,0.940], verify(det_check):[0.940,0.992], trust:[0.992,1.000]
------------------------------------------------------------------------------
Policy                  Verif Spend   Exploit Loss     Total Cost    Net Utility
------------------------------------------------------------------------------
chow (ladder)            47871.90       56960.00      104831.90      294528.10
static >= 0.85                 0.00      419520.00      419520.00     -150810.00
verify-all (human)        125000.00        7360.00      132360.00      277465.00
------------------------------------------------------------------------------
chow audit rate: 91.15%
```

<!-- bench-provenance:start -->
> **Library time:** median **5.69 ms** (IQR 4.81 to 47.93 ms, the wide upper quartile is this shared bench VM under load) over 5 runs · wall time 183.60 ms · Linux x86_64 VM · rustc 1.91.1 · Python 3.12.3 · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## The Agent Economics Suite

`chow` is part of an eleven-library pure-Rust + Python microeconomic stack for reliable multi-agent systems:

| Library | Mechanism | Production Problem Solved |
| :--- | :--- | :--- |
| **`chow`** *(this repo)* | Costly State Verification & Bellman Cascades | Routes noisy inspection tiers & Stackelberg spot audits (`-75.0%` cost vs. static cutoff). |
| [**`ville`**](https://github.com/david-engelmann/ville) | Anytime-Valid Betting E-Processes & A/B | Sequential evals, drift detectors & `e-BH` FDR (`-63.6%` samples, valid $\alpha \le 5\%$). |
| [**`brierbook`**](https://github.com/david-engelmann/brierbook) | Cholesky Correlation LMSR & Truth Serum | Discounts correlated LLM judge clones + small-$N$ RBTS (`82.2%` vs. `63.0%` majority vote). |
| [**`kantor`**](https://github.com/david-engelmann/kantor) | Picard Min-Cut & Shadow-Price Context Compiler | Exact DAG ancestor closures with KV-cache & spam pricing (`100.3%` util @ `19.0%` cost). |
| [**`deror`**](https://github.com/david-engelmann/deror) | Karma Clearinghouse, Bundles & Cycle Netting | Non-monetary Gale-Shapley / Walrasian locks & deadlock swaps (`1.0 ep` p99, `0` lockouts). |
| [**`pigou`**](https://github.com/david-engelmann/pigou) | EIP-1559 Congestion Tolls & Naor Admission | Multi-resource token base-fees & queue tolls (`0` HTTP 429 storms, live `kantor` $\lambda_t$). |
| [**`weitzman`**](https://github.com/david-engelmann/weitzman) | Pandora's Box Optimal Sequential Search | Exact reservation-price Best-of-$N$ & DAG probing (`>55%` compute saved vs. fixed Best-of-$N$). |
| [**`myerson`**](https://github.com/david-engelmann/myerson) | Counterfactual DAG Shapley & Agent Pruning | Order-ideal Harsanyi attribution, synergy matrices & deadweight subagent pruning. |
| [**`vickrey`**](https://github.com/david-engelmann/vickrey) | Second-Score Auctions, VCG & Escrows | Multi-attribute subagent procurement & Holmström–Laffont anti-shirking bonds. |
| [**`kamenica`**](https://github.com/david-engelmann/kamenica) | Rational Inattention & Persuasion Auditing | Blahut–Arimoto telemetry compression & selective-disclosure sycophancy detection. |
| [**`walras`**](https://github.com/david-engelmann/walras) | Fisher DRF & Arrow–Debreu General Equilibrium | Multi-resource Eisenberg–Gale / Leontief DRF shadow prices & 11-crate full-stack clearing. |

---

## License

MIT License — Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
