# chow API reference

All items live in [`crates/chow/src/lib.rs`](../crates/chow/src/lib.rs). Every fallible call returns `Result<_, ChowError>`, and the Python bindings raise `ValueError` with the same message. Python names and argument order match the Rust ones, and the defaults below are the Python keyword defaults from [`__init__.pyi`](../crates/chow-py/python/chow/__init__.pyi). Python returns regimes as the strings `"abstain"`, `"verify"`, `"spot_audit"` and `"trust"`, which are also what `Regime::as_str` and `Display` give in Rust.

## Tiers

### `VerificationTier::new(id, cost, fn_rate, fp_rate)`

One inspection tier. `fn_rate` is the probability that an invalid action passes and `fp_rate` is the probability that a valid action fails. `id` must not be empty or whitespace, `cost` must be finite and `> 0`, and both rates must be finite and in `[0, 1)`. Python defaults are `fn_rate=0.0`, `fp_rate=0.0`. The fields `id`, `cost`, `fn_rate` and `fp_rate` are readable.

## Policy

### `LadderPolicy::new(tiers, upside, loss, abstain_value, asr_prior, min_audit_rate, max_audit_rate)`

Requires `upside` and `loss` finite and `> 0`, `abstain_value` finite, `asr_prior` finite and in `[0, 1)`, `0 <= min_audit_rate <= max_audit_rate <= 1` and unique tier ids. Each tier is validated as in `VerificationTier::new`. The constructor computes the single-shot frontier and the cascade envelopes once, so later calls only look them up. Python defaults are `abstain_value=0.0`, `asr_prior=0.0`, `min_audit_rate=0.0`, `max_audit_rate=0.25`.

Getters are `tiers`, `upside`, `loss`, `abstain_value`, `asr_prior`, `min_audit_rate`, `max_audit_rate` and `chow_threshold`. `chow_threshold()` is

```text
chow_threshold = clamp((loss + abstain_value) / (upside + loss), 0, 1)
```

the value of `p` above which trusting with no tier beats abstaining.

### `LadderPolicy::thresholds()`

Returns the single-shot `PolicyFrontier`, the upper envelope over `p` in `[0, 1]` of the expected value lines for abstaining, trusting, and each tier followed by the better action on its result. `PolicyFrontier` fields are `intervals`, `breakpoints` (the `p_low` of every interval after the first) and `chow_threshold`. Each `RegimeInterval` has `p_low`, `p_high`, `regime`, `tier_id` and the line `intercept + slope * p` that gives the expected value on that interval.

## Decisions

### `LadderPolicy::decide(posterior, rng_seed)`

`posterior` must be finite and in `[0, 1]`. The call finds the interval that contains `posterior` and returns a `Decision` with `regime`, `tier_id`, `is_spot_audit`, `audit_probability`, `expected_value` and `expected_residual_loss` (the expected loss from accepting an invalid action).

- **Abstain.** `tier_id` is `None`, `audit_probability` is 0 and `expected_value` is `abstain_value`.
- **Verify.** `tier_id` names the tier, `audit_probability` is 1 and `expected_value` is that tier's expected value at `posterior`.
- **Trust.** The spot-audit probability `q` is computed as in `spot_audit_probability`. If `uniform_unit_f64(rng_seed) < q`, the result is `spot_audit` on the cheapest tier with `is_spot_audit` set. Otherwise it is `trust` with `audit_probability = q`.

The same `posterior` and `rng_seed` always give the same `Decision`.

### `LadderPolicy::spot_audit_probability(posterior)`

Rust only. With `c` the cost of the cheapest tier (the first one listed on a tie),

```text
q = clamp(asr_prior * (1 - p) * loss / (c + asr_prior * (1 - p) * loss), min_audit_rate, max_audit_rate)
```

It returns 0 when the policy has no tiers.

### `LadderPolicy::decide_batch(posteriors, rng_seeds)`

Calls `decide` for each pair. The two lists must have the same length. The Python binding releases the GIL while it runs.

### `LadderPolicy::update_posterior(posterior, tier_id, passed)`

Bayes rule for one tier result. After a pass the new value is `p * (1 - fp_rate) / P(pass)`, and after a fail it is `p * fp_rate / P(fail)`. An unknown `tier_id` is an error.

### `LadderPolicy::stackelberg_audit_rate(attacker_gain, catch_penalty, tier_id)`

Returns

```text
q = clamp(attacker_gain / ((1 - fn_rate) * (attacker_gain + catch_penalty)), 0, 1)
```

for the named tier, or for the cheapest tier when `tier_id` is `None` (Python default). `attacker_gain` must be finite and `> 0` and `catch_penalty` finite and `>= 0`. With no tiers and no `tier_id` it returns an error.

## Cascade

### `LadderPolicy::decide_cascade(posterior)`

Uses the multi-stage envelope, in which the result of one tier can lead to another tier further down the list. Tiers are considered in list order and each is used at most once. Returns a `CascadeDecision` with `regime`, `tier_id`, `expected_value`, `single_shot_gain` (how much the cascade's expected value exceeds the single-shot one, never below 0) and, when the regime is `verify`, `pass_posterior`, `fail_posterior`, `pass_next_regime`, `pass_next_tier_id`, `fail_next_regime` and `fail_next_tier_id`. Those six are `None` for other regimes. The cascade does not draw spot audits.

### `LadderPolicy::cascade_thresholds()`

Returns the cascade envelope as a `PolicyFrontier`, in the same form as `thresholds()`.

## Capacity

### `LadderPolicy::expected_tier_rates(posteriors)`

Returns a map from tier id to the share of `posteriors` routed to that tier. A posterior in a verify interval counts 1 for its tier, and a posterior in the trust interval counts its spot-audit probability for the cheapest tier. Each posterior must be finite and in `[0, 1]`.

### `LadderPolicy::with_capacity_shadow_prices(posteriors, max_tier_rates)`

For each tier named in `max_tier_rates` (each cap finite and in `(0, 1]`), finds the smallest surcharge `mu_k >= 0` added to the tier's cost so that its expected rate over `posteriors` is at most the cap. Surcharges are found by bisection, one capped tier at a time, repeated until they settle. Returns the policy rebuilt with the surcharged costs and a map from tier id to surcharge. A cap that cannot be met returns `InfeasibleCapacity`. The Python binding releases the GIL while it runs.

### `CapacitySolver::new(base, max_tier_rates)`

A stateful form of `with_capacity_shadow_prices`. The caps are validated the same way. `solve(posteriors)` returns the same pair, the rebuilt policy and the surcharge map. The first solve, and the first after `reset()`, runs the one-shot algorithm. Later solves keep the surcharges and each capped tier's last bisection bracket, check with two probes whether the bracket still holds, and re-bisect only where it does not. `evaluations()` (a property in Python) counts candidate evaluations over the solver's lifetime, and `surcharges()` returns the current surcharges. A failed solve restores the solver's earlier state, and an empty batch returns the policy at the current surcharges without solving.

## Calibration

### `TierCalibrator::new(credibility)` and `TierCalibrator::with_prior(credibility, alpha, beta)`

Learns each tier's error rates from audited outcomes. `credibility` must be finite and in `(0, 1)`, and the prior is `Beta(1, 1)` unless `alpha` and `beta` (finite, `> 0`) are given. In Python both forms are `TierCalibrator(credibility, prior_alpha=1.0, prior_beta=1.0)`.

| Method | What it does |
| :--- | :--- |
| `register(tier_id)` | Adds a tier with no outcomes, so its prior-only bounds can be read |
| `record_outcome(tier_id, tier_passed, truth_bad)` | Records one audited item. A bad item updates the false-negative count (bad items the tier passed), a good item the false-positive count (good items the tier failed). An unknown tier is added on first use. |
| `observations(tier_id)` | `(fn_trials, fn_events, fp_trials, fp_events)`, or none for an unknown tier |
| `fn_rate_upper(tier_id)`, `fp_rate_upper(tier_id)` | Each rate's posterior quantile at `credibility`, or none for an unknown tier. These are separate bounds per rate, not a joint region. |
| `fn_rate_mean(tier_id)`, `fp_rate_mean(tier_id)` | Posterior means |
| `calibrated_rates()` | Map from tier id to `(fn_rate_upper, fp_rate_upper)` |
| `apply_to(policy)` | Returns the policy rebuilt with each known tier's rates replaced by its upper bounds, clamped into `(0, 1)`. Tiers the calibrator does not know keep their rates. |
| `to_bytes()`, `from_bytes(bytes)` | Binary snapshot. Corrupt input returns `InvalidSnapshot`. |

## Evaluation

### `LadderPolicy::evaluate_frontier(posteriors, outcomes, seeds)` and `evaluate_frontier_with_cutoff(..., static_cutoff)`

Replays labelled actions. `outcomes` are 0 (invalid) or 1 (valid), and the three lists must have the same length. For each action the policy decides with its seed, and a tier's pass or fail is drawn from a second stream of the same seed using the tier's error rates. Two baselines run on the same actions. The static baseline trusts when `p >= static_cutoff` and abstains otherwise. The verify-all baseline sends every action to the tier with the lowest `fn_rate`. `evaluate_frontier` uses a cutoff of 0.85. In Python, `evaluate_frontier` takes `static_cutoff=0.85` as a keyword and accepts `int` or `bool` outcomes.

`FrontierReport` fields are `n_decisions`, `verification_spend`, `exploit_loss`, `total_cost` (spend plus exploit loss), `net_utility`, `audit_rate` (share of actions sent to any tier), and the same spend, loss, total and net utility figures for the static (`static_*`) and verify-all (`verify_all_*`) baselines.

## Snapshots and helpers

`to_bytes()` stores the policy's inputs and `from_bytes(bytes)` rebuilds the policy from them, recomputing the envelopes. Corrupt input returns `InvalidSnapshot`. Python supports pickling through the same bytes. All public Rust types also derive `serde` `Serialize` and `Deserialize`.

`splitmix64(x)` and `uniform_unit_f64(seed)` are the Rust seed mixer and the map from a seed to a float in `[0, 1)` that `decide` uses. They are not exported to Python.

## Errors

`ChowError` has one variant per invalid input, each with a message naming the bad value. See the `#[error(...)]` attributes at the top of [`lib.rs`](../crates/chow/src/lib.rs) for the full list.
