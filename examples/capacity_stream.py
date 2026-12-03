"""Keep capacity surcharges between batches with `CapacitySolver`.

Human review can take at most 10% of traffic. Each batch shifts the
posteriors a little. A solver kept across batches starts from its last
surcharges, so it needs fewer candidate evaluations than solving each
batch from scratch. Both respect the cap, and the warm surcharge never
falls below the cold one.
"""

from __future__ import annotations

from chow import CapacitySolver, LadderPolicy, VerificationTier


def batch(step: int) -> list[float]:
    shift = 0.004 * step
    return [min(1.0, 0.55 + shift + 0.44 * i / 199) for i in range(200)]


def main() -> None:
    policy = LadderPolicy(
        [
            VerificationTier("lint", cost=0.8, fn_rate=0.22, fp_rate=0.02),
            VerificationTier("human", cost=5.0, fn_rate=0.005, fp_rate=0.005),
        ],
        upside=70.0,
        loss=260.0,
        asr_prior=0.05,
    )
    caps = {"human": 0.10}

    warm = CapacitySolver(policy, caps)
    cold_evaluations = 0
    for step in range(5):
        posteriors = batch(step)
        throttled, mu = warm.solve(posteriors)
        cold = CapacitySolver(policy, caps)
        _, cold_mu = cold.solve(posteriors)
        cold_evaluations += cold.evaluations
        share = throttled.expected_tier_rates(posteriors)["human"]
        print(
            f"batch {step}: human share {share:.3f}, "
            f"surcharge warm {mu['human']:.3f} cold {cold_mu['human']:.3f}"
        )
    print(f"evaluations: warm {warm.evaluations}, cold {cold_evaluations}")


if __name__ == "__main__":
    main()
