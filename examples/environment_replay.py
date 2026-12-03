"""Replay a policy whose believed tier rates differ from the true ones.

The policy believes its judge misses 2% of bad actions. In the environment
the judge misses 25%. `evaluate_frontier` replays the actions under the
believed rates, and `evaluate_frontier_in_environment` routes with the
believed rates but draws each pass or fail from the true ones.
"""

from __future__ import annotations

from chow import LadderPolicy, VerificationTier


def main() -> None:
    believed = [
        VerificationTier("judge", cost=2.0, fn_rate=0.02, fp_rate=0.02),
        VerificationTier("human", cost=12.0, fn_rate=0.005, fp_rate=0.005),
    ]
    true_tiers = [
        VerificationTier("judge", cost=2.0, fn_rate=0.25, fp_rate=0.02),
        VerificationTier("human", cost=12.0, fn_rate=0.005, fp_rate=0.005),
    ]
    policy = LadderPolicy(believed, upside=60.0, loss=300.0, asr_prior=0.05)

    n = 2000
    posteriors = [0.30 + 0.69 * ((i * 37) % n) / n for i in range(n)]
    outcomes = [1 if ((i * 7919) % 1000) / 1000 < p else 0 for i, p in enumerate(posteriors)]
    seeds = list(range(n))

    as_believed = policy.evaluate_frontier(posteriors, outcomes, seeds)
    as_true = policy.evaluate_frontier_in_environment(true_tiers, posteriors, outcomes, seeds)
    for name, r in [("believed rates", as_believed), ("true rates", as_true)]:
        print(
            f"{name:<15} spend {r.verification_spend:9.2f}  exploit loss {r.exploit_loss:9.2f}  "
            f"net utility {r.net_utility:10.2f}"
        )


if __name__ == "__main__":
    main()
