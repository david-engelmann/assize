"""The quickstart ladder against the two simple rules it replaces.

The script replays 2,000 labelled actions, with posteriors spread evenly
over [0, 1), through the quickstart's three-tier policy and reads the two
baselines that `evaluate_frontier` computes on the same actions. The static
rule trusts every action with a posterior at or above a cutoff and abstains
on the rest. The verify-all rule sends every action to the tier with the
lowest miss rate. It then prints the single-shot and cascade frontiers, the
exact lines the policy routes by.
"""

from __future__ import annotations

from chow import LadderPolicy, VerificationTier


def main() -> None:
    tiers = [
        VerificationTier("det_check", cost=0.80, fn_rate=0.22, fp_rate=0.02),
        VerificationTier("llm_judge", cost=4.00, fn_rate=0.07, fp_rate=0.015),
        VerificationTier("human_review", cost=12.50, fn_rate=0.005, fp_rate=0.005),
    ]
    policy = LadderPolicy(tiers=tiers, upside=65.0, loss=320.0, asr_prior=0.11, min_audit_rate=0.02, max_audit_rate=0.35)

    n = 2000
    posteriors = [((i * 37) % n) / n for i in range(n)]
    outcomes = [1 if ((i * 7919) % 1000) / 1000 < p else 0 for i, p in enumerate(posteriors)]
    seeds = list(range(n))

    for cutoff in (0.85, 0.95):
        r = policy.evaluate_frontier(posteriors, outcomes, seeds, static_cutoff=cutoff)
        print(f"{r.n_decisions} actions, static cutoff {cutoff}")
        print(f"  {'rule':<12} {'spend':>9} {'exploit loss':>13} {'total cost':>11} {'net utility':>12}")
        print(f"  {'ladder':<12} {r.verification_spend:9.2f} {r.exploit_loss:13.2f} {r.total_cost:11.2f} {r.net_utility:12.2f}")
        print(f"  {'static':<12} {0.0:9.2f} {r.static_exploit_loss:13.2f} {r.static_total_cost:11.2f} {r.static_net_utility:12.2f}")
        print(
            f"  {'verify all':<12} {r.verify_all_spend:9.2f} {r.verify_all_exploit_loss:13.2f} "
            f"{r.verify_all_total_cost:11.2f} {r.verify_all_net_utility:12.2f}"
        )
        print(f"  ladder audit rate {r.audit_rate:.4f}")

    for name, frontier in (("single shot", policy.thresholds()), ("cascade", policy.cascade_thresholds())):
        print(f"{name} breakpoints: {[round(b, 4) for b in frontier.breakpoints]}")
        for seg in frontier.intervals:
            tier = seg.tier_id or "-"
            print(
                f"  [{seg.p_low:.4f}, {seg.p_high:.4f}] {seg.regime:<7} {tier:<13} "
                f"EV = {seg.intercept:+9.3f} {seg.slope:+9.3f} x p"
            )


if __name__ == "__main__":
    main()
