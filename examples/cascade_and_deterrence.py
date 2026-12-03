"""Route through more than one tier, update after a result, and size a deterrent audit rate.

`decide_cascade` plans a first tier and says where the action goes after
a pass or a fail, using the posterior each result produces.
`update_posterior` applies one tier's result to `p`. `stackelberg_audit_rate`
gives the audit rate at which a deliberate exploit stops paying for an
attacker with the given gain and catch penalty. `decide_batch` routes many
actions at once with one seed each.
"""

from __future__ import annotations

from chow import LadderPolicy, VerificationTier


def main() -> None:
    policy = LadderPolicy(
        [
            VerificationTier("det_check", cost=0.80, fn_rate=0.22, fp_rate=0.02),
            VerificationTier("llm_judge", cost=4.00, fn_rate=0.07, fp_rate=0.015),
            VerificationTier("human_review", cost=12.50, fn_rate=0.005, fp_rate=0.005),
        ],
        upside=65.0,
        loss=320.0,
        asr_prior=0.11,
        min_audit_rate=0.02,
        max_audit_rate=0.35,
    )

    for p in [0.55, 0.80, 0.95]:
        c = policy.decide_cascade(p)
        single = policy.decide(p, 0)
        print(f"p={p:.2f}: first {c.regime}({c.tier_id}), EV {c.expected_value:.2f} against single-shot {single.expected_value:.2f}")
        if c.pass_posterior is not None and c.fail_posterior is not None:
            print(
                f"  pass -> p={c.pass_posterior:.3f}, then {c.pass_next_regime}({c.pass_next_tier_id})"
                f" | fail -> p={c.fail_posterior:.3f}, then {c.fail_next_regime}({c.fail_next_tier_id})"
            )

    p = policy.update_posterior(0.80, "llm_judge", True)
    print(f"p=0.80 after llm_judge passes: {p:.4f}")
    p = policy.update_posterior(0.80, "llm_judge", False)
    print(f"p=0.80 after llm_judge fails: {p:.4f}")

    rate = policy.stackelberg_audit_rate(attacker_gain=40.0, catch_penalty=200.0)
    print(f"audit rate that removes the profit from a 40.0 gain against a 200.0 penalty: {rate:.4f}")

    decisions = policy.decide_batch([0.10, 0.50, 0.97, 0.995], [1, 2, 3, 4])
    print("batch:", [(d.regime, d.tier_id) for d in decisions])


if __name__ == "__main__":
    main()
