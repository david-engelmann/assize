# chow examples

Each script runs as is with the virtual environment from the [README's Python install](../README.md#python-build-from-a-clone) active, for example `python examples/quickstart.py`. The README shows the output of the first five scripts, and this page shows the output of the newer one.

| Script | What it shows |
| :--- | :--- |
| [quickstart.py](./quickstart.py) | The regime intervals of a three-tier ladder and five routed actions |
| [cascade_and_deterrence.py](./cascade_and_deterrence.py) | `decide_cascade` routes with their pass and fail branches, `update_posterior`, `stackelberg_audit_rate` and `decide_batch` |
| [calibration.py](./calibration.py) | `TierCalibrator` learning a judge tier's error rates from 200 audited outcomes and rebuilding the ladder |
| [capacity_stream.py](./capacity_stream.py) | One `CapacitySolver` kept across five drifting batches against a fresh solve per batch |
| [environment_replay.py](./environment_replay.py) | `evaluate_frontier` against `evaluate_frontier_in_environment` when the believed judge error rate is wrong |
| [policy_vs_baselines.py](./policy_vs_baselines.py) | The quickstart ladder against the static cutoff and verify-all baselines on 2,000 actions, then the single-shot and cascade frontier lines |

The Rust example is [crates/chow/examples/quickstart.rs](../crates/chow/examples/quickstart.rs), run with `cargo run -q -p chow --example quickstart`.

## The ladder against simple rules

```sh
python examples/policy_vs_baselines.py
```

Output:

```text
2000 actions, static cutoff 0.85
  rule             spend  exploit loss  total cost  net utility
  ladder        12658.30       3840.00    16498.30     44991.70
  static            0.00       7360.00     7360.00     10645.00
  verify all    25000.00       3200.00    28200.00     36540.00
  ladder audit rate 0.7800
2000 actions, static cutoff 0.95
  rule             spend  exploit loss  total cost  net utility
  ladder        12658.30       3840.00    16498.30     44991.70
  static            0.00        640.00      640.00      5730.00
  verify all    25000.00       3200.00    28200.00     36540.00
  ladder audit rate 0.7800
single shot breakpoints: [0.2127, 0.6104, 0.9397, 0.9916]
  [0.0000, 0.2127] abstain -             EV =    +0.000    +0.000 x p
  [0.2127, 0.6104] verify  human_review  EV =   -14.100   +66.275 x p
  [0.6104, 0.9397] verify  llm_judge     EV =   -26.400   +86.425 x p
  [0.9397, 0.9916] verify  det_check     EV =   -71.200  +134.100 x p
  [0.9916, 1.0000] trust   -             EV =  -320.000  +385.000 x p
cascade breakpoints: [0.0399, 0.2756, 0.79, 0.8041, 0.9376, 0.9851, 0.9961]
  [0.0000, 0.0399] abstain -             EV =    +0.000    +0.000 x p
  [0.0399, 0.2756] verify  det_check     EV =    -1.897   +47.542 x p
  [0.2756, 0.7900] verify  det_check     EV =    -6.608   +64.633 x p
  [0.7900, 0.8041] verify  det_check     EV =    -9.493   +68.284 x p
  [0.8041, 0.9376] verify  det_check     EV =   -13.383   +73.122 x p
  [0.9376, 0.9851] verify  det_check     EV =   -75.090  +138.938 x p
  [0.9851, 0.9961] verify  det_check     EV =   -91.792  +155.893 x p
  [0.9961, 1.0000] trust   -             EV =  -320.000  +385.000 x p
```

On these actions the ladder spends 12,658.30 on checks and loses 3,840.00 to bad actions it let through, for a net utility of 44,991.70. Sending everything to `human_review` loses less to bad actions (3,200.00) but spends 25,000.00 and nets 36,540.00. The static rule spends nothing. At a cutoff of 0.85 it loses 7,360.00 and nets 10,645.00, and at 0.95 it loses only 640.00 but abstains on so much that it nets 5,730.00. The ladder sends 78% of actions to a tier. That matches its frontier, which abstains below 0.2127, trusts above 0.9916 with an occasional spot audit, and checks everything in between. Each frontier line is the expected value of its regime, so at `p = 0.5` the `human_review` line gives -14.100 + 66.275 x 0.5 = 19.04. The cascade frontier starts verifying earlier, at 0.0399, and always starts with `det_check`, because its result can send the action on to another tier.
