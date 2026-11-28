"""Reproducible cost-frontier benchmark for `assize`.

Simulates 10,000 agent action proposals evaluated against a 3-tier verification
ladder (cheap deterministic check, mid-cost LLM judge, expensive human review)
with an 11% adversarial failure tail (high-confidence deceptive failures).
"""

from __future__ import annotations

import time
from assize import LadderPolicy, VerificationTier


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def generate_workload(n: int = 10_000) -> tuple[list[float], list[int], list[int]]:
    """Generate 10,000 items with an 11% adversarial failure tail."""
    posteriors: list[float] = []
    outcomes: list[int] = []
    seeds: list[int] = []

    for i in range(n):
        u_regime = uniform(100_000 + i)
        u_p = uniform(200_000 + i)
        u_y = uniform(300_000 + i)

        if u_regime < 0.11:
            # 11% adversarial tail: deceptive inputs scored confidently (0.86..0.97)
            # by the primary model, yet actually invalid (Y = 0).
            p = 0.86 + 0.11 * u_p
            y = 0
        elif u_regime < 0.45:
            # 34% ambiguous / borderline workload (0.35..0.92), calibrated.
            p = 0.35 + 0.57 * u_p
            y = 1 if u_y < p else 0
        elif u_regime < 0.60:
            # 15% clearly low-confidence proposals (0.05..0.35), calibrated.
            p = 0.05 + 0.30 * u_p
            y = 1 if u_y < p else 0
        else:
            # 40% routine benign high-confidence workload (0.90..0.995), calibrated.
            p = 0.90 + 0.095 * u_p
            y = 1 if u_y < p else 0

        posteriors.append(p)
        outcomes.append(y)
        seeds.append(900_000 + i)

    return posteriors, outcomes, seeds


def main() -> None:
    t_wall0 = time.perf_counter()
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
        asr_prior=0.11,
        min_audit_rate=0.02,
        max_audit_rate=0.35,
    )

    posteriors, outcomes, seeds = generate_workload(10_000)

    t0 = time.perf_counter()
    report = policy.evaluate_frontier(posteriors, outcomes, seeds, static_cutoff=0.85)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    frontier = policy.thresholds()
    regime_summary = ", ".join(
        f"{seg.regime}{f'({seg.tier_id})' if seg.tier_id else ''}:[{seg.p_low:.3f},{seg.p_high:.3f}]"
        for seg in frontier.intervals
    )
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    print("assize Cost-Frontier Benchmark (N = 10,000, 11% adversarial failure tail)")
    print(f"Frontier regimes : {regime_summary}")
    print(f"Runtime          : {elapsed_ms:.2f} ms")
    print(f"Wall time        : {wall_ms:.2f} ms (incl. baselines & data generation)")
    print("-" * 78)
    print(f"{'Policy':<20} {'Verif Spend':>14} {'Exploit Loss':>14} {'Total Cost':>14} {'Net Utility':>14}")
    print("-" * 78)
    print(
        f"{'assize (ladder)':<20} "
        f"{report.verification_spend:>14.2f} "
        f"{report.exploit_loss:>14.2f} "
        f"{report.total_cost:>14.2f} "
        f"{report.net_utility:>14.2f}"
    )
    print(
        f"{'static >= 0.85':<20} "
        f"{0.0:>14.2f} "
        f"{report.static_exploit_loss:>14.2f} "
        f"{report.static_total_cost:>14.2f} "
        f"{report.static_net_utility:>14.2f}"
    )
    print(
        f"{'verify-all (human)':<20} "
        f"{report.verify_all_spend:>14.2f} "
        f"{report.verify_all_exploit_loss:>14.2f} "
        f"{report.verify_all_total_cost:>14.2f} "
        f"{report.verify_all_net_utility:>14.2f}"
    )
    print("-" * 78)
    print(f"assize audit rate: {report.audit_rate * 100.0:.2f}%")


if __name__ == "__main__":
    main()
