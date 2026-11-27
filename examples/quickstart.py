"""30-second quickstart for `assize`."""

from __future__ import annotations

from assize import LadderPolicy, VerificationTier


def main() -> None:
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

    frontier = policy.thresholds()
    print(f"Unverified Chow threshold: {frontier.chow_threshold:.3f}")
    for seg in frontier.intervals:
        label = f"{seg.regime}({seg.tier_id})" if seg.tier_id else seg.regime
        print(f"  p in [{seg.p_low:.3f}, {seg.p_high:.3f}] -> {label}")

    for p, seed in [(0.12, 1), (0.45, 2), (0.80, 3), (0.96, 4), (0.996, 5)]:
        d = policy.decide(posterior=p, rng_seed=seed)
        print(
            f"p={p:.3f} -> regime={d.regime:<10} tier={str(d.tier_id):<13} "
            f"audit_p={d.audit_probability:.3f} EV={d.expected_value:+.2f}"
        )


if __name__ == "__main__":
    main()
