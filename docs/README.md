# chow docs

This folder documents the `chow` crate and its Python bindings. Every page names the function in [`crates/chow/src/lib.rs`](../crates/chow/src/lib.rs) that does the work, so you can read the code behind each statement.

| Page | What it covers |
| :--- | :--- |
| [api.md](./api.md) | Each public type and function, its inputs, its result fields and the errors it returns |
| [../README.md](../README.md) | What the crate does, a run from a clone with its real output, and the scope table |
| [../crates/chow/examples/quickstart.rs](../crates/chow/examples/quickstart.rs) | The Rust example shown in the README |
| [../examples/quickstart.py](../examples/quickstart.py) | The same flow through the Python bindings |
| [../crates/chow/tests/phase1_oracles.rs](../crates/chow/tests/phase1_oracles.rs) | Tests that check the frontier, the cascade and the capacity surcharges against independent oracles |
| [../benchmarks/bench_cost_frontier.py](../benchmarks/bench_cost_frontier.py) | The benchmark script, with recorded results in [../benchmarks/results/latest.json](../benchmarks/results/latest.json) |
| [demo/capture.py](./demo/capture.py) | Renders a real command's output to an SVG, used for [../assets/demo.svg](../assets/demo.svg) |
| [../CHANGELOG.md](../CHANGELOG.md) | Changes by release |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Local checks to run before a pull request |

Running `cargo doc --no-deps -p chow --open` builds the API reference locally from the `///` comments in the source.

## The three parts

1. **Single-shot ladder.** Each action has a probability `p` of being valid. Trusting it pays `upside` if valid and costs `loss` if not, abstaining pays `abstain_value`, and sending it to a tier costs that tier's `cost` and then acts on a noisy pass or fail. `LadderPolicy::new` computes the best of these as exact intervals over `p`, and `decide` looks up the interval for one action. See [api.md](./api.md#policy).
2. **Spot audits.** In the trust regime an attacker could aim for actions the scorer rates highly. `decide` sends a seeded random share of trusted actions to the cheapest tier, with a probability that grows with `asr_prior` and the expected loss, clamped to `[min_audit_rate, max_audit_rate]`. `stackelberg_audit_rate` gives the rate that removes the profit from a deliberate exploit. See [api.md](./api.md#decisions).
3. **Cascade and capacity.** `decide_cascade` lets a tier's result send the action on to another tier when that has a higher expected value, and reports where each result goes next. `with_capacity_shadow_prices` raises the effective cost of tiers whose expected share of traffic exceeds a cap until the cap holds. See [api.md](./api.md#cascade) and [api.md](./api.md#capacity).
