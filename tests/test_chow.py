from __future__ import annotations

import math
import pickle
import pytest

import chow
from chow import CapacitySolver, LadderPolicy, TierCalibrator, VerificationTier


def test_chow_threshold_and_perfect_verifier_boundaries() -> None:
    upside = 40.0
    loss = 60.0
    tau = loss / (upside + loss)  # 0.60

    expensive = VerificationTier("expensive", cost=30.0, fn_rate=0.0, fp_rate=0.0)
    direct_policy = LadderPolicy([expensive], upside=upside, loss=loss, abstain_value=0.0)
    frontier_direct = direct_policy.thresholds()

    assert math.isclose(frontier_direct.chow_threshold, tau, rel_tol=0.0, abs_tol=1e-12)
    assert len(frontier_direct.intervals) == 2
    assert math.isclose(frontier_direct.breakpoints[0], tau, rel_tol=0.0, abs_tol=1e-12)
    assert direct_policy.decide(tau - 1e-5, 0).regime == "abstain"
    assert direct_policy.decide(tau + 1e-5, 0).regime == "trust"

    c_v = 12.0
    exact = VerificationTier("exact", cost=c_v, fn_rate=0.0, fp_rate=0.0)
    policy = LadderPolicy([exact], upside=upside, loss=loss, abstain_value=0.0)
    frontier = policy.thresholds()

    assert [seg.regime for seg in frontier.intervals] == ["abstain", "verify", "trust"]
    assert math.isclose(frontier.breakpoints[0], c_v / upside, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(frontier.breakpoints[1], 1.0 - c_v / loss, rel_tol=0.0, abs_tol=1e-12)

    assert policy.decide(0.799, 7).regime == "verify"
    assert policy.decide(0.801, 7).regime == "trust"
    assert policy.decide(0.80, 7).regime == "trust"


def test_multi_tier_ladder_ordering_and_parity() -> None:
    tiers = [
        VerificationTier("lint", cost=1.0, fn_rate=0.30, fp_rate=0.05),
        VerificationTier("judge", cost=4.0, fn_rate=0.08, fp_rate=0.02),
        VerificationTier("human", cost=15.0, fn_rate=0.01, fp_rate=0.005),
    ]
    policy = LadderPolicy(tiers, upside=50.0, loss=150.0, abstain_value=0.0)
    frontier = policy.thresholds()

    assert frontier.intervals[0].p_low == 0.0
    assert frontier.intervals[-1].p_high == 1.0
    for seg in frontier.intervals:
        mid = 0.5 * (seg.p_low + seg.p_high)
        dec = policy.decide(mid, 123)
        assert dec.regime == seg.regime
        assert dec.tier_id == seg.tier_id
        expected_line_val = seg.intercept + seg.slope * mid
        assert math.isclose(dec.expected_value, expected_line_val, rel_tol=1e-11, abs_tol=1e-11)


def test_dynamic_bellman_cascade_stackelberg_batch_and_pickle() -> None:
    t1 = VerificationTier("coarse_filter", cost=1.0, fn_rate=0.02, fp_rate=0.25)
    t2 = VerificationTier("human_arb", cost=10.0, fn_rate=0.0, fp_rate=0.0)
    policy = LadderPolicy([t1, t2], upside=60.0, loss=120.0, abstain_value=0.0)

    ss = policy.decide(0.75, 1)
    cas = policy.decide_cascade(0.75)
    assert cas.expected_value > ss.expected_value + 2.0
    assert cas.single_shot_gain > 2.0
    assert cas.tier_id == "coarse_filter"
    assert cas.pass_next_regime == "trust"
    assert cas.fail_next_regime == "verify"
    assert cas.fail_next_tier_id == "human_arb"
    assert cas.fail_posterior is not None
    assert math.isclose(
        cas.fail_posterior,
        policy.update_posterior(0.75, "coarse_filter", False),
        abs_tol=1e-12,
    )

    cas_frontier = policy.cascade_thresholds()
    assert len(cas_frontier.intervals) >= 3

    q_stack = policy.stackelberg_audit_rate(20.0, 80.0, "coarse_filter")
    assert math.isclose(q_stack, 20.0 / (0.98 * 100.0), abs_tol=1e-12)

    batch = policy.decide_batch([0.05, 0.75, 0.99], [1, 2, 3])
    assert [d.regime for d in batch] == ["abstain", "verify", "trust"]

    restored = pickle.loads(pickle.dumps(policy))
    assert math.isclose(
        restored.decide_cascade(0.75).expected_value, cas.expected_value, abs_tol=1e-12
    )


def test_monotonicity_in_loss_and_verification_cost() -> None:
    base_tier = VerificationTier("audit", cost=5.0, fn_rate=0.05, fp_rate=0.02)
    expensive_tier = VerificationTier("audit", cost=14.0, fn_rate=0.05, fp_rate=0.02)

    low_loss = LadderPolicy([base_tier], upside=50.0, loss=40.0, asr_prior=0.10, max_audit_rate=0.5)
    high_loss = LadderPolicy([base_tier], upside=50.0, loss=160.0, asr_prior=0.10, max_audit_rate=0.5)
    high_cost = LadderPolicy([expensive_tier], upside=50.0, loss=160.0, asr_prior=0.10, max_audit_rate=0.5)

    assert high_loss.chow_threshold > low_loss.chow_threshold
    assert high_loss.thresholds().breakpoints[-1] > low_loss.thresholds().breakpoints[-1]
    assert high_loss.decide(0.98, 0).audit_probability > low_loss.decide(0.98, 0).audit_probability

    width_base = sum(
        s.p_high - s.p_low for s in high_loss.thresholds().intervals if s.regime == "verify"
    )
    width_expensive = sum(
        s.p_high - s.p_low for s in high_cost.thresholds().intervals if s.regime == "verify"
    )
    assert width_expensive < width_base
    assert high_cost.decide(0.75, 0).expected_value < high_loss.decide(0.75, 0).expected_value
    assert high_cost.decide(0.98, 0).audit_probability < high_loss.decide(0.98, 0).audit_probability


def test_spot_audit_convergence_and_determinism() -> None:
    tiers = [
        VerificationTier("cheap", cost=2.0, fn_rate=0.12, fp_rate=0.02),
        VerificationTier("deep", cost=20.0, fn_rate=0.01, fp_rate=0.01),
    ]
    rho = 0.40
    loss = 250.0
    p = 0.992
    policy = LadderPolicy(
        tiers,
        upside=60.0,
        loss=loss,
        abstain_value=0.0,
        asr_prior=rho,
        min_audit_rate=0.02,
        max_audit_rate=0.50,
    )

    adv = rho * (1.0 - p) * loss
    expected_q = max(0.02, min(0.50, adv / (2.0 + adv)))

    n_trials = 25_000
    spot_count = 0
    for seed in range(n_trials):
        d1 = policy.decide(p, seed)
        d2 = policy.decide(p, seed)
        assert d1.regime == d2.regime
        assert d1.is_spot_audit == d2.is_spot_audit
        assert math.isclose(d1.audit_probability, expected_q, rel_tol=0.0, abs_tol=1e-12)
        if d1.is_spot_audit:
            assert d1.regime == "spot_audit"
            assert d1.tier_id == "cheap"
            spot_count += 1
        else:
            assert d1.regime == "trust"
            assert d1.tier_id is None

    empirical_rate = spot_count / n_trials
    assert abs(empirical_rate - expected_q) < 0.008


def test_evaluate_frontier_invariants() -> None:
    tiers = [
        VerificationTier("rule", cost=1.0, fn_rate=0.25, fp_rate=0.02),
        VerificationTier("judge", cost=5.0, fn_rate=0.05, fp_rate=0.01),
    ]
    policy = LadderPolicy(tiers, upside=30.0, loss=150.0, asr_prior=0.10)
    posteriors = [0.05, 0.45, 0.78, 0.92, 0.99] * 40
    outcomes = [0, 0, 1, 1, 1] * 40
    seeds = list(range(len(posteriors)))

    report = policy.evaluate_frontier(posteriors, outcomes, seeds)
    assert report.n_decisions == 200
    assert math.isclose(report.total_cost, report.verification_spend + report.exploit_loss)
    assert math.isclose(report.static_total_cost, report.static_exploit_loss)
    assert math.isclose(
        report.verify_all_total_cost, report.verify_all_spend + report.verify_all_exploit_loss
    )
    assert 0.0 <= report.audit_rate <= 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": "", "cost": 1.0},
        {"id": "t", "cost": 0.0},
        {"id": "t", "cost": -2.0},
        {"id": "t", "cost": float("nan")},
        {"id": "t", "cost": float("inf")},
        {"id": "t", "cost": 1.0, "fn_rate": -0.01},
        {"id": "t", "cost": 1.0, "fn_rate": 1.0},
        {"id": "t", "cost": 1.0, "fp_rate": 1.0},
        {"id": "t", "cost": 1.0, "fp_rate": float("nan")},
    ],
)
def test_tier_validation_raises_value_error(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        VerificationTier(**kwargs)  # type: ignore[arg-type]


def test_policy_and_decide_validation_raises_value_error() -> None:
    t = VerificationTier("t1", cost=1.0)
    with pytest.raises(ValueError):
        LadderPolicy([t, t], upside=10.0, loss=10.0)
    with pytest.raises(ValueError):
        LadderPolicy([t], upside=0.0, loss=10.0)
    with pytest.raises(ValueError):
        LadderPolicy([t], upside=10.0, loss=-5.0)
    with pytest.raises(ValueError):
        LadderPolicy([t], upside=10.0, loss=10.0, abstain_value=float("inf"))
    with pytest.raises(ValueError):
        LadderPolicy([t], upside=10.0, loss=10.0, asr_prior=1.0)
    with pytest.raises(ValueError):
        LadderPolicy([t], upside=10.0, loss=10.0, min_audit_rate=0.4, max_audit_rate=0.2)

    policy = LadderPolicy([t], upside=10.0, loss=10.0)
    for bad_p in [-0.01, 1.01, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            policy.decide(bad_p, 0)
    with pytest.raises(ValueError):
        policy.decide(0.5, -1)
    with pytest.raises(ValueError):
        policy.evaluate_frontier([0.5, 0.6], [1], [0, 1])
    with pytest.raises(ValueError):
        policy.evaluate_frontier([0.5], [2], [0])
    with pytest.raises(ValueError):
        LadderPolicy.from_bytes(b"invalid")


def test_boundary_posteriors_max_u64_seed_and_outside_option() -> None:
    empty_policy = LadderPolicy([], upside=60.0, loss=40.0, abstain_value=10.0)
    assert math.isclose(empty_policy.chow_threshold, 0.50, rel_tol=0.0, abs_tol=1e-12)
    assert empty_policy.decide(0.0, 0).regime == "abstain"
    assert empty_policy.decide(1.0, (1 << 64) - 1).regime == "trust"

    t = VerificationTier("v1", cost=2.0, fn_rate=0.05, fp_rate=0.02)
    pol = LadderPolicy([t], upside=50.0, loss=100.0, asr_prior=0.15)
    d_zero = pol.decide(0.0, (1 << 64) - 1)
    d_one = pol.decide(1.0, (1 << 64) - 1)
    assert d_zero.regime == "abstain"
    assert d_one.regime == "trust"
    assert d_one.audit_probability == 0.0
    assert "Decision(" in repr(d_one)
    assert "VerificationTier(" in repr(t)


def test_capacity_shadow_prices_and_expected_rates() -> None:
    tiers = [
        VerificationTier("lint", cost=0.8, fn_rate=0.22, fp_rate=0.02),
        VerificationTier("human", cost=5.0, fn_rate=0.005, fp_rate=0.005),
    ]
    pol = LadderPolicy(tiers, upside=70.0, loss=260.0, asr_prior=0.05)
    posteriors = [0.55 + 0.44 * i / 199.0 for i in range(200)]
    base_rates = pol.expected_tier_rates(posteriors)
    assert base_rates["human"] > 0.20

    throttled, mus = pol.with_capacity_shadow_prices(posteriors, {"human": 0.10})
    assert mus["human"] > 0.0
    assert throttled.expected_tier_rates(posteriors)["human"] <= 0.10 + 1e-6


def test_public_exports() -> None:
    assert set(chow.__all__) == {
        "CapacitySolver",
        "CascadeDecision",
        "Decision",
        "FrontierReport",
        "LadderPolicy",
        "PolicyFrontier",
        "RegimeInterval",
        "TierCalibrator",
        "VerificationTier",
    }


def test_phase1_frontier_argmax_and_cascade_python() -> None:
    tiers = [
        VerificationTier("cheap", cost=0.4, fn_rate=0.30, fp_rate=0.05),
        VerificationTier("deep", cost=1.5, fn_rate=0.05, fp_rate=0.02),
    ]
    pol = LadderPolicy(tiers, upside=9.0, loss=7.0, abstain_value=0.5)
    frontier = pol.thresholds()
    assert frontier.intervals[0].p_low == 0.0
    assert frontier.intervals[-1].p_high == 1.0

    def branch_best(t: VerificationTier, p: float) -> float:
        a_, b_ = t.fp_rate, t.fn_rate
        p_pass = p * (1 - a_) + (1 - p) * b_
        pass_best = max(p * (1 - a_) * 9.0 - (1 - p) * b_ * 7.0, p_pass * 0.5)
        fail_best = max(p * a_ * 9.0 - (1 - p) * (1 - b_) * 7.0, (1 - p_pass) * 0.5)
        return -t.cost + pass_best + fail_best

    cascade = pol.cascade_thresholds()
    for i in range(21):
        p = i / 20
        want = max(0.5, -7.0 + 16.0 * p, *(branch_best(t, p) for t in tiers))
        seg = next(s for s in frontier.intervals if s.p_low <= p < s.p_high or (p == 1.0 and s.p_high == 1.0))
        assert math.isclose(seg.intercept + seg.slope * p, want, abs_tol=1e-9)
        cseg = next(s for s in cascade.intervals if s.p_low <= p < s.p_high or (p == 1.0 and s.p_high == 1.0))
        assert cseg.intercept + cseg.slope * p >= want - 1e-9


def test_tier_calibrator_bounds_and_apply_to() -> None:
    cal = TierCalibrator(0.95)
    cal.register("judge_panel")
    # Prior-only bound for Beta(1, 1) at 0.95 is 0.95 itself.
    assert cal.fn_rate_upper("judge_panel") == pytest.approx(0.95, abs=1e-9)
    assert cal.fn_rate_upper("ghost") is None
    # 30 passes in 100 bad items, 10 fails in 100 good items.
    for i in range(100):
        cal.record_outcome("judge_panel", i < 30, True)
        cal.record_outcome("judge_panel", i >= 10, False)
    assert cal.observations("judge_panel") == (100, 30, 100, 10)
    fn_up = cal.fn_rate_upper("judge_panel")
    assert fn_up is not None and 0.30 < fn_up < 0.45
    assert cal.fn_rate_mean("judge_panel") == pytest.approx(31 / 102, abs=1e-9)

    tiers = [
        VerificationTier("lint", cost=1.0, fn_rate=0.30, fp_rate=0.05),
        VerificationTier("judge_panel", cost=12.5, fn_rate=0.08, fp_rate=0.02),
    ]
    pol = LadderPolicy(tiers, upside=100.0, loss=400.0, asr_prior=0.11)
    applied = cal.apply_to(pol)
    judge = applied.tiers[1]
    assert judge.fn_rate == pytest.approx(fn_up, abs=1e-9)
    assert applied.tiers[0].fn_rate == 0.30  # unknown to the calibrator

    # Snapshot roundtrip.
    restored = TierCalibrator.from_bytes(cal.to_bytes())
    assert restored.observations("judge_panel") == (100, 30, 100, 10)
    assert restored.fn_rate_upper("judge_panel") == pytest.approx(fn_up, abs=1e-12)
    with pytest.raises(ValueError):
        TierCalibrator(1.0)
    with pytest.raises(ValueError):
        TierCalibrator(0.95, prior_alpha=0.0)


def test_capacity_solver_warm_stream_matches_cold() -> None:
    tiers = [
        VerificationTier("lint", cost=1.0, fn_rate=0.30, fp_rate=0.05),
        VerificationTier("judge_panel", cost=12.5, fn_rate=0.08, fp_rate=0.02),
        VerificationTier("human_audit", cost=40.0, fn_rate=0.01, fp_rate=0.005),
    ]
    pol = LadderPolicy(
        tiers, upside=100.0, loss=400.0, abstain_value=0.0,
        asr_prior=0.11, min_audit_rate=0.02, max_audit_rate=0.35,
    )
    caps = {"judge_panel": 0.45, "human_audit": 0.20}

    # Rolling window, SplitMix64 stream identical in spirit to
    # the Rust oracle: 5% turnover, centre drift +0.006.
    state = 0x777

    def rnd() -> float:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) % (1 << 64)
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) % (1 << 64)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % (1 << 64)
        return ((z ^ (z >> 31)) >> 11) / float(1 << 53)

    centre = 0.50
    pool = [min(1.0, max(0.0, centre + (rnd() - 0.5) * 0.55)) for _ in range(400)]
    warm = CapacitySolver(pol, caps)
    cold_evals = 0
    for _ in range(12):
        centre += 0.006
        pool = pool[20:] + [
            min(1.0, max(0.0, centre + (rnd() - 0.5) * 0.55)) for _ in range(20)
        ]
        cold = CapacitySolver(pol, caps)
        cold_pol, cold_mu = cold.solve(pool)
        cold_evals += cold.evaluations
        warm_pol, warm_mu = warm.solve(pool)
        for tid, cap in caps.items():
            assert warm_pol.expected_tier_rates(pool)[tid] <= cap + 1e-5
            assert warm_mu[tid] >= cold_mu[tid] - 1e-9
    assert warm.evaluations * 5 < cold_evals
    warm.reset()
    assert all(v == 0.0 for v in warm.surcharges().values())


def test_evaluate_frontier_in_environment_and_default_calibrator() -> None:
    believed = [
        VerificationTier("lint", cost=0.6, fn_rate=0.02, fp_rate=0.01),
        VerificationTier("human", cost=9.5, fn_rate=0.005, fp_rate=0.005),
    ]
    true_env = [
        VerificationTier("lint", cost=0.6, fn_rate=0.60, fp_rate=0.01),
        VerificationTier("human", cost=9.5, fn_rate=0.005, fp_rate=0.005),
    ]
    assumed = LadderPolicy(believed, upside=75.0, loss=280.0, asr_prior=0.10)
    oracle = LadderPolicy(true_env, upside=75.0, loss=280.0, asr_prior=0.10)

    posteriors = [0.50 + 0.45 * i / 299.0 for i in range(300)]
    outcomes = [int(i % 4 != 0) for i in range(300)]
    seeds = [20_000 + i for i in range(300)]

    r_base = assumed.evaluate_frontier(posteriors, outcomes, seeds, static_cutoff=0.80)
    r_self = assumed.evaluate_frontier_in_environment(
        believed, posteriors, outcomes, seeds, static_cutoff=0.80
    )
    r_kw = assumed.evaluate_frontier(
        posteriors, outcomes, seeds, static_cutoff=0.80, environment_tiers=believed
    )
    assert r_base.net_utility == r_self.net_utility == r_kw.net_utility
    assert r_base.verification_spend == r_self.verification_spend

    cal = TierCalibrator()
    assert cal.credibility == pytest.approx(0.95)
    for i in range(300):
        bad = (i % 4 == 0)
        lint_pass = (i % 10 < 6) if bad else (i % 100 != 0)
        cal.record_outcome("lint", lint_pass, bad)
        cal.record_outcome("human", False if bad else True, bad)

    calibrated = cal.apply_to(assumed)
    r_miss = assumed.evaluate_frontier_in_environment(
        true_env, posteriors, outcomes, seeds, static_cutoff=0.80
    )
    r_cal = calibrated.evaluate_frontier_in_environment(
        true_env, posteriors, outcomes, seeds, static_cutoff=0.80
    )
    r_orc = oracle.evaluate_frontier_in_environment(
        true_env, posteriors, outcomes, seeds, static_cutoff=0.80
    )
    assert r_orc.net_utility >= r_cal.net_utility - 50.0
    assert r_cal.net_utility > r_miss.net_utility + 300.0

    with pytest.raises(ValueError, match="unknown tier id"):
        assumed.evaluate_frontier_in_environment(
            [VerificationTier("lint", cost=0.6, fn_rate=0.2, fp_rate=0.01)],
            posteriors,
            outcomes,
            seeds,
        )

