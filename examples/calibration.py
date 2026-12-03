"""Learn a tier's error rates from audited outcomes with `TierCalibrator`.

The judge tier claims a 2% false-negative rate. The audit log below holds
200 audited items, 60 of them bad, and the judge passed 9 of the bad ones.
The calibrator reads the rates as 95% upper credible bounds and rebuilds
the policy with them, which moves the ladder's regime intervals.
"""

from __future__ import annotations

from chow import LadderPolicy, TierCalibrator, VerificationTier


def show(name: str, policy: LadderPolicy) -> None:
    print(name)
    for seg in policy.thresholds().intervals:
        label = f"{seg.regime}({seg.tier_id})" if seg.tier_id else seg.regime
        print(f"  p in [{seg.p_low:.3f}, {seg.p_high:.3f}] -> {label}")


def main() -> None:
    policy = LadderPolicy(
        [
            VerificationTier("judge", cost=2.0, fn_rate=0.02, fp_rate=0.02),
            VerificationTier("human", cost=12.0, fn_rate=0.005, fp_rate=0.005),
        ],
        upside=60.0,
        loss=300.0,
        asr_prior=0.05,
    )

    # (tier_passed, truth_bad) for each audited item
    audit_log = (
        [(True, True)] * 9  # bad items the judge passed
        + [(False, True)] * 51  # bad items the judge failed
        + [(False, False)] * 4  # good items the judge failed
        + [(True, False)] * 136  # good items the judge passed
    )
    cal = TierCalibrator(0.95)
    for passed, truth_bad in audit_log:
        cal.record_outcome("judge", passed, truth_bad)

    print(f"judge fn_rate claimed 0.020, mean {cal.fn_rate_mean('judge'):.3f}, upper {cal.fn_rate_upper('judge'):.3f}")
    print(f"judge fp_rate claimed 0.020, mean {cal.fp_rate_mean('judge'):.3f}, upper {cal.fp_rate_upper('judge'):.3f}")
    show("claimed rates", policy)
    show("calibrated rates", cal.apply_to(policy))


if __name__ == "__main__":
    main()
