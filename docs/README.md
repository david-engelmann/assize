# chow docs

This folder documents the `chow` crate and its Python bindings. Every page names the function in [`crates/chow/src/lib.rs`](../crates/chow/src/lib.rs) that does the work, so you can read the code behind each statement.

| Page | What it covers |
| :--- | :--- |
| [api.md](./api.md) | Each public type and function, its inputs, its result fields and the errors it returns |
| [how-it-works.md](./how-it-works.md) | One action at p = 0.80 worked through the formulas, checked against `decide` |
| [../examples/README.md](../examples/README.md) | Every runnable example and what it shows |
| [../README.md](../README.md) | What the crate does, a run from a clone with its real output, and the scope table |
| [../crates/chow/examples/quickstart.rs](../crates/chow/examples/quickstart.rs) | The Rust example shown in the README |
| [../examples/quickstart.py](../examples/quickstart.py) | The same flow through the Python bindings |
| [../examples/cascade_and_deterrence.py](../examples/cascade_and_deterrence.py) | `decide_cascade` routes with their pass and fail branches, `update_posterior`, `stackelberg_audit_rate` and `decide_batch` |
| [../examples/calibration.py](../examples/calibration.py) | `TierCalibrator` learning a judge tier's error rates from audited outcomes and rebuilding the ladder |
| [../examples/capacity_stream.py](../examples/capacity_stream.py) | One `CapacitySolver` kept across drifting batches against a fresh solve per batch |
| [../examples/environment_replay.py](../examples/environment_replay.py) | `evaluate_frontier` against `evaluate_frontier_in_environment` when the believed judge error rate is wrong |
| [../examples/policy_vs_baselines.py](../examples/policy_vs_baselines.py) | The ladder against the static cutoff and verify-all baselines, and the frontier lines, explained in [../examples/README.md](../examples/README.md#the-ladder-against-simple-rules) |
| [../crates/chow/tests/phase1_oracles.rs](../crates/chow/tests/phase1_oracles.rs) | Tests that check the frontier, the cascade and the capacity surcharges against independent oracles |
| [../benchmarks/bench_cost_frontier.py](../benchmarks/bench_cost_frontier.py) | The benchmark script, with recorded results in [../benchmarks/results/latest.json](../benchmarks/results/latest.json) |
| [../benchmarks/bench_capacity_stream.py](../benchmarks/bench_capacity_stream.py) | The warm versus cold `CapacitySolver` stream benchmark, with recorded results in [../benchmarks/results/stream_latest.json](../benchmarks/results/stream_latest.json) |
| [demo/capture.py](./demo/capture.py) | Renders a real command's output to an SVG, used for [../assets/demo.svg](../assets/demo.svg) |
| [../CHANGELOG.md](../CHANGELOG.md) | Changes by release |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Local checks to run before a pull request |

Running `cargo doc --no-deps -p chow --open` builds the API reference locally from the `///` comments in the source.

## The parts

1. **Single-shot ladder.** Each action has a probability `p` of being valid. Trusting it pays `upside` if valid and costs `loss` if not, abstaining pays `abstain_value`, and sending it to a tier costs that tier's `cost` and then acts on a noisy pass or fail. `LadderPolicy::new` computes the best of these as exact intervals over `p`, and `decide` looks up the interval for one action. See [api.md](./api.md#policy).
2. **Spot audits.** In the trust regime an attacker could aim for actions the scorer rates highly. `decide` sends a seeded random share of trusted actions to the cheapest tier, with a probability that grows with `asr_prior` and the expected loss, clamped to `[min_audit_rate, max_audit_rate]`. `stackelberg_audit_rate` gives the rate that removes the profit from a deliberate exploit. See [api.md](./api.md#decisions).
3. **Cascade and capacity.** `decide_cascade` lets a tier's result send the action on to another tier when that has a higher expected value, and reports where each result goes next. `with_capacity_shadow_prices` raises the effective cost of tiers whose expected share of traffic exceeds a cap until the cap holds. `CapacitySolver` keeps those surcharges between batches so a slowly changing stream needs fewer evaluations. See [api.md](./api.md#cascade) and [api.md](./api.md#capacity).
4. **Calibration.** A tier's `fn_rate` and `fp_rate` start as claims. `TierCalibrator` updates a Beta posterior for each from audited outcomes, and `apply_to` rebuilds the policy at the upper credible bounds. See [api.md](./api.md#calibration).
5. **Replay.** `evaluate_frontier` replays labelled actions against a static cutoff and a verify-all baseline. `evaluate_frontier_in_environment` routes with the policy's believed tier rates and draws each result from separate true rates, to show what a wrong belief costs. See [api.md](./api.md#evaluation).
