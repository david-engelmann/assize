# chow examples

Each script runs as is with the virtual environment from the [README's Python install](../README.md#python-build-from-a-clone) active, for example `python examples/quickstart.py`. The README shows each script's real output.

| Script | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | The regime intervals of a three-tier ladder and five routed actions |
| [cascade_and_deterrence.py](./cascade_and_deterrence.py) | `decide_cascade` routes with their pass and fail branches, `update_posterior`, `stackelberg_audit_rate` and `decide_batch` |
| [calibration.py](./calibration.py) | `TierCalibrator` learning a judge tier's error rates from 200 audited outcomes and rebuilding the ladder |
| [capacity_stream.py](./capacity_stream.py) | One `CapacitySolver` kept across five drifting batches against a fresh solve per batch |
| [environment_replay.py](./environment_replay.py) | `evaluate_frontier` against `evaluate_frontier_in_environment` when the believed judge error rate is wrong |

The Rust example is [crates/chow/examples/quickstart.rs](../crates/chow/examples/quickstart.rs), run with `cargo run -q -p chow --example quickstart`.
