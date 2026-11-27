# assize

Deterministic costly state verification ladder and randomized spot-audit scheduler in pure Rust (`assize`) with zero-overhead Python bindings (`PyO3` + `maturin`).

## Mathematical Model

Consider a binary latent validity state $Y \in \{0, 1\}$ ($1$ = valid, $0$ = failure) with prior belief $P(Y=1) = p \in [0, 1]$, upside payoff $H > 0$, failure loss $L > 0$, and outside abstain payoff $O \in \mathbb{R}$.

Given an ordered ladder of noisy verification tiers $k \in \{1, \dots, K\}$ with inspection cost $c_k > 0$, false-negative rate $\beta_k = P(\text{pass} \mid Y=0) \in [0, 1)$, and false-positive rate $\alpha_k = P(\text{fail} \mid Y=1) \in [0, 1)$:

1. **Direct Trust:** $E[U_{\text{trust}}](p) = pH - (1 - p)L$
2. **Direct Abstain:** $E[U_{\text{abstain}}](p) = O$
3. **Verify at Tier $k$:**
   - $P(\text{pass}) = p(1 - \alpha_k) + (1 - p)\beta_k$, $\quad P(\text{fail}) = 1 - P(\text{pass})$
   - $p_{\text{pass}} = \frac{p(1 - \alpha_k)}{P(\text{pass})}$, $\quad p_{\text{fail}} = \frac{p\alpha_k}{P(\text{fail})}$
   - Post-signal optimal expected utility:
     $$E[U_k](p) = -c_k + P(\text{pass})\max\!\big(p_{\text{pass}}H - (1 - p_{\text{pass}})L,\; O\big) + P(\text{fail})\max\!\big(p_{\text{fail}}H - (1 - p_{\text{fail}})L,\; O\big)$$
4. **Randomized Spot Audits (`Trust` regime):** When direct `Trust` maximizes deterministic expected utility and `asr_prior` $\rho \in [0, 1)$ is active, select the lowest-cost tier $k^*$ with $\beta_{k^*} < 1$ and audit with probability
   $$q^*(p, \rho) = \operatorname{clamp}\!\left(\frac{\rho (1 - p) L}{c_{k^*} + \rho (1 - p) L},\; q_{\min},\; q_{\max}\right)$$
   using deterministic `SplitMix64` sampling keyed on `rng_seed`.

## Usage

### Rust

```rust
use assize::{LadderPolicy, VerificationTier};

let tiers = vec![
    VerificationTier::new("det_check", 0.80, 0.22, 0.02)?,
    VerificationTier::new("llm_judge", 4.00, 0.07, 0.015)?,
    VerificationTier::new("human_review", 12.50, 0.005, 0.005)?,
];
let policy = LadderPolicy::new(tiers, 65.0, 320.0, 0.0, 0.11, 0.02, 0.35)?;

let decision = policy.decide(0.78, 42)?;
let frontier = policy.thresholds();
```

### Python

```python
from assize import LadderPolicy, VerificationTier

tiers = [
    VerificationTier("det_check", cost=0.80, fn_rate=0.22, fp_rate=0.02),
    VerificationTier("llm_judge", cost=4.00, fn_rate=0.07, fp_rate=0.015),
    VerificationTier("human_review", cost=12.50, fn_rate=0.005, fp_rate=0.005),
]
policy = LadderPolicy(tiers, upside=65.0, loss=320.0, asr_prior=0.11)

decision = policy.decide(posterior=0.78, rng_seed=42)
frontier = policy.thresholds()
```

## Benchmark (`benchmarks/bench_cost_frontier.py`)

Measured over 10,000 simulated agent decisions with a 3-tier verification ladder and an 11% high-confidence adversarial failure tail:

```text
assize Cost-Frontier Benchmark (N = 10,000, 11% adversarial failure tail)
Frontier regimes : abstain:[0.000,0.213], verify(human_review):[0.213,0.610], verify(llm_judge):[0.610,0.940], verify(det_check):[0.940,0.992], trust:[0.992,1.000]
Runtime          : 23.38 ms
------------------------------------------------------------------------------
Policy                  Verif Spend   Exploit Loss     Total Cost    Net Utility
------------------------------------------------------------------------------
assize (ladder)            47871.90       56960.00      104831.90      294528.10
static >= 0.85                 0.00      419520.00      419520.00     -150810.00
verify-all (human)        125000.00        7360.00      132360.00      277465.00
------------------------------------------------------------------------------
assize audit rate: 91.15%
```

## License

MIT License — Copyright (c) 2026 David Engelmann.
