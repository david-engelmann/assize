# How chow decides

This page follows one action through the formulas in the README's [Mathematical Specification](../README.md#mathematical-specification), using the three-tier ladder from the [Quickstart](../README.md#quickstart). The Python block at the end prints every number in the tables below and checks the result against `LadderPolicy.decide`.

## The inputs

The action pays `upside` H = 65 if it is valid and costs `loss` L = 320 if it is not. Abstaining pays O = 0. The validity probability is p = 0.80.

| Tier | Cost | `fn_rate` (passes a bad action) | `fp_rate` (fails a good action) |
| :--- | ---: | ---: | ---: |
| `det_check` | 0.80 | 0.22 | 0.02 |
| `llm_judge` | 4.00 | 0.07 | 0.015 |
| `human_review` | 12.50 | 0.005 | 0.005 |

## Acting without a tier

Trusting the action is worth p H minus (1 minus p) L, which is 0.80 x 65 minus 0.20 x 320 = 52 minus 64 = -12.00. Abstaining is worth 0. Without inspection, chow would abstain.

## Sending the action to one tier

A tier passes the action with probability p (1 minus `fp_rate`) plus (1 minus p) `fn_rate`. After a pass or a fail, p is updated by Bayes' rule, and chow then takes the better of trusting and abstaining at the new p. The value of the tier is that expected result minus the tier's cost.

For `llm_judge`, the pass probability is 0.80 x 0.985 + 0.20 x 0.07 = 0.802. After a pass, p becomes 0.788 / 0.802 = 0.9825, and trusting is worth 0.9825 x 65 minus 0.0175 x 320 = 58.28. After a fail, p becomes 0.012 / 0.198 = 0.0606, so chow abstains for 0. The tier is worth 0.802 x 58.28 minus 4.00 = 42.74.

| Choice | P(pass) | p after a pass | p after a fail | Value |
| :--- | ---: | ---: | ---: | ---: |
| Trust | | | | -12.00 |
| Abstain | | | | 0.00 |
| `det_check` | 0.828 | 0.9469 | 0.0930 | 36.08 |
| `llm_judge` | 0.802 | 0.9825 | 0.0606 | 42.74 |
| `human_review` | 0.797 | 0.9987 | 0.0197 | 38.92 |

`llm_judge` has the highest value, so `decide(0.80, seed)` returns `verify` with tier `llm_judge` and expected value 42.74. The cheap check leaves too many bad actions through, and human review costs more than the extra accuracy is worth at this p.

## Spot audits in the trust regime

Near p = 1 trusting wins, but an attacker could aim for actions that score this high. chow sends a seeded random share q of trusted actions to the cheapest tier, where q = rho (1 minus p) L / (c + rho (1 minus p) L), clamped to `[min_audit_rate, max_audit_rate]`. With `asr_prior` rho = 0.11, p = 0.996 and the `det_check` cost c = 0.80, q = 0.1408 / 0.9408 = 0.150, inside the clamp of 0.02 to 0.35.

## Check it yourself

With the virtual environment from the README's Python install active, run this block.

```python
from chow import LadderPolicy, VerificationTier

H, L, O = 65.0, 320.0, 0.0
tiers = [("det_check", 0.80, 0.22, 0.02), ("llm_judge", 4.00, 0.07, 0.015), ("human_review", 12.50, 0.005, 0.005)]
policy = LadderPolicy(
    [VerificationTier(t, cost=c, fn_rate=fn, fp_rate=fp) for t, c, fn, fp in tiers],
    upside=H, loss=L, asr_prior=0.11, min_audit_rate=0.02, max_audit_rate=0.35,
)

p = 0.80
print(f"trust {p * H - (1 - p) * L:.2f}, abstain {O:.2f}")
for t, c, fn, fp in tiers:
    p_pass = p * (1 - fp) + (1 - p) * fn
    post_pass = p * (1 - fp) / p_pass
    post_fail = p * fp / (1 - p_pass)
    ev = -c + p_pass * max(post_pass * H - (1 - post_pass) * L, O) + (1 - p_pass) * max(post_fail * H - (1 - post_fail) * L, O)
    print(f"{t:<13} P(pass) {p_pass:.3f}, p after pass {post_pass:.4f}, p after fail {post_fail:.4f}, value {ev:.2f}")
d = policy.decide(p, 1)
print(f"decide: {d.regime} {d.tier_id} {d.expected_value:.2f}")

p, rho, c = 0.996, 0.11, 0.80
q = rho * (1 - p) * L / (c + rho * (1 - p) * L)
print(f"spot audit at p={p}: q = {q:.3f}, library {policy.decide(p, 1).audit_probability:.3f}")
```

Output:

```text
trust -12.00, abstain 0.00
det_check     P(pass) 0.828, p after pass 0.9469, p after fail 0.0930, value 36.08
llm_judge     P(pass) 0.802, p after pass 0.9825, p after fail 0.0606, value 42.74
human_review  P(pass) 0.797, p after pass 0.9987, p after fail 0.0197, value 38.92
decide: verify llm_judge 42.74
spot audit at p=0.996: q = 0.150, library 0.150
```
