"""Rolling-window capacity-solver benchmark for `chow` 0.4.0.

The capacity shadow-price solve is re-run as new decisions
arrive. This bench models that deployment as a rolling window:
a pool of 400 posteriors, each step dropping the oldest 5% and
drawing replacements around a centre that drifts +0.006 per
step, for 30 steps (SplitMix64, seed 0x777). Two caps bind
the stream (judge_panel 0.45, human_audit 0.20).

Cold: a fresh `CapacitySolver` per step (equivalent to the
one-shot `with_capacity_shadow_prices`). Warm: one persistent
solver across the stream. The headline comparison is candidate
evaluations, the deterministic count of candidate policy
builds plus rate integrations, which is load-independent.
Wall times are reported alongside (min of 3 interleaved
repetitions) and move with the evaluation counts.

Writes `benchmarks/results/stream_latest.json`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from importlib.metadata import version as pkg_version

from chow import CapacitySolver, LadderPolicy, VerificationTier

MASK = (1 << 64) - 1


class Stream:
    def __init__(self, seed: int, n: int, centre: float, spread: float) -> None:
        self.state = seed
        self.centre = centre
        self.spread = spread
        self.pool = [self.draw(centre) for _ in range(n)]

    def draw(self, centre: float) -> float:
        # SplitMix64 stream transition, identical to the Rust
        # oracle's: advance the state, mix the new state.
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        u = ((z ^ (z >> 31)) >> 11) / float(1 << 53)
        return min(1.0, max(0.0, centre + (u - 0.5) * self.spread))

    def next_batch(self, drift: float) -> list[float]:
        self.centre += drift
        turnover = len(self.pool) // 20
        self.pool = self.pool[turnover:] + [
            self.draw(self.centre) for _ in range(turnover)
        ]
        return list(self.pool)


def build_policy() -> LadderPolicy:
    tiers = [
        VerificationTier("lint", cost=1.0, fn_rate=0.30, fp_rate=0.05),
        VerificationTier("judge_panel", cost=12.5, fn_rate=0.08, fp_rate=0.02),
        VerificationTier("human_audit", cost=40.0, fn_rate=0.01, fp_rate=0.005),
    ]
    return LadderPolicy(
        tiers,
        upside=100.0,
        loss=400.0,
        abstain_value=0.0,
        asr_prior=0.11,
        min_audit_rate=0.02,
        max_audit_rate=0.35,
    )


CAPS = {"judge_panel": 0.45, "human_audit": 0.20}
STEPS = 30


def run_stream(policy: LadderPolicy, warm_solver: bool) -> tuple[int, float]:
    stream = Stream(0x777, 400, 0.50, 0.55)
    solver = CapacitySolver(policy, CAPS)
    evals = 0
    t0 = time.perf_counter()
    for _ in range(STEPS):
        batch = stream.next_batch(0.006)
        if warm_solver:
            solver.solve(batch)
            evals = solver.evaluations
        else:
            cold = CapacitySolver(policy, CAPS)
            cold.solve(batch)
            evals += cold.evaluations
    return evals, (time.perf_counter() - t0) * 1000.0


def main() -> None:
    policy = build_policy()
    cold_evals, warm_evals = 0, 0
    cold_ms: list[float] = []
    warm_ms: list[float] = []
    for _ in range(3):
        cold_evals, ms = run_stream(policy, warm_solver=False)
        cold_ms.append(ms)
        warm_evals, ms = run_stream(policy, warm_solver=True)
        warm_ms.append(ms)
    result = {
        "bench_script": "benchmarks/bench_capacity_stream.py",
        "caps": CAPS,
        "cold_evaluations": cold_evals,
        "cold_wall_ms_min_of_3": round(min(cold_ms), 2),
        "evaluation_ratio": round(cold_evals / warm_evals, 2),
        "machine": {
            "cpu": platform.machine(),
            "loadavg": [round(x, 2) for x in os.getloadavg()],
            "platform": platform.platform(),
            "python": platform.python_version(),
            "rustc": subprocess.run(
                ["rustc", "--version"], capture_output=True, text=True, check=True
            ).stdout.strip(),
        },
        "measured_at_parent_sha": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
        "repo": "chow",
        "steps": STEPS,
        "version": pkg_version("chow"),
        "warm_evaluations": warm_evals,
        "warm_wall_ms_min_of_3": round(min(warm_ms), 2),
    }
    out = os.path.join(
        os.path.dirname(__file__), "results", "stream_latest.json"
    )
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
