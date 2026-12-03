//! Phase 2 oracles for chow 0.4.0: `TierCalibrator` Beta
//! posteriors and credible bounds against closed forms and a
//! known-rate simulation, and the warm-started `CapacitySolver`
//! against the cold one-shot solve on drifting streams.

use std::collections::BTreeMap;

use chow::{CapacitySolver, ChowError, LadderPolicy, TierCalibrator, VerificationTier};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn uniform(state: &mut u64) -> f64 {
    (splitmix(state) >> 11) as f64 / (1u64 << 53) as f64
}

fn three_tier_policy() -> LadderPolicy {
    LadderPolicy::new(
        vec![
            VerificationTier::new("lint", 1.0, 0.30, 0.05).unwrap(),
            VerificationTier::new("judge_panel", 12.5, 0.08, 0.02).unwrap(),
            VerificationTier::new("human_audit", 40.0, 0.01, 0.005).unwrap(),
        ],
        100.0,
        400.0,
        0.0,
        0.11,
        0.02,
        0.35,
    )
    .unwrap()
}

fn batch(state: &mut u64, n: usize, centre: f64, spread: f64) -> Vec<f64> {
    (0..n)
        .map(|_| (centre + (uniform(state) - 0.5) * spread).clamp(0.0, 1.0))
        .collect()
}

// ---------------------------------------------------------------------
// TierCalibrator
// ---------------------------------------------------------------------

#[test]
fn beta_quantile_closed_forms_via_prior_only_bounds() {
    // Beta(1, 1) is uniform: the q-quantile is q itself.
    let mut cal = TierCalibrator::new(0.95).unwrap();
    cal.register("t");
    assert!((cal.fn_rate_upper("t").unwrap() - 0.95).abs() < 1e-9);
    // Beta(2, 1): CDF x^2, quantile sqrt(q). A (2, 1) posterior
    // arises from prior (1, 1) plus one event in one trial.
    let mut cal2 = TierCalibrator::new(0.75).unwrap();
    cal2.record_outcome("t", true, true);
    assert!((cal2.fn_rate_upper("t").unwrap() - 0.75_f64.sqrt()).abs() < 1e-9);
    // Beta(1, 2): CDF 1 - (1 - x)^2, quantile 1 - sqrt(1 - q).
    let mut cal3 = TierCalibrator::new(0.75).unwrap();
    cal3.record_outcome("t", false, true);
    assert!((cal3.fn_rate_upper("t").unwrap() - (1.0 - 0.25_f64.sqrt())).abs() < 1e-9);
    // Symmetric Beta(a, a) has median 1/2: prior (1,1) + 40
    // events in 80 trials gives Beta(41, 41).
    let mut cal4 = TierCalibrator::new(0.5).unwrap();
    for i in 0..80 {
        cal4.record_outcome("t", i < 40, true);
    }
    assert!((cal4.fn_rate_upper("t").unwrap() - 0.5).abs() < 1e-9);
}

#[test]
fn calibrator_validation_and_unknown_tiers() {
    assert!(matches!(
        TierCalibrator::new(1.0),
        Err(ChowError::InvalidCredibility(_))
    ));
    assert!(matches!(
        TierCalibrator::new(0.0),
        Err(ChowError::InvalidCredibility(_))
    ));
    assert!(matches!(
        TierCalibrator::with_prior(0.95, 0.0, 1.0),
        Err(ChowError::InvalidBetaPrior { .. })
    ));
    let cal = TierCalibrator::new(0.95).unwrap();
    assert_eq!(cal.fn_rate_upper("nope"), None);
    assert_eq!(cal.observations("nope"), None);
}

#[test]
fn calibrator_learns_known_rates_and_bounds_cover() {
    // True fn_rate 0.10, fp_rate 0.04. Feed 40,000 audited
    // outcomes per class from a fixed SplitMix stream.
    let mut cal = TierCalibrator::new(0.95).unwrap();
    let mut state = 0xABCD_1234_u64;
    for _ in 0..40_000 {
        // fn_rate = P(pass | bad) = 0.10.
        let passed = uniform(&mut state) < 0.10;
        cal.record_outcome("judge_panel", passed, true);
    }
    for _ in 0..40_000 {
        let failed = uniform(&mut state) < 0.04; // fp_rate = P(fail | good)
        cal.record_outcome("judge_panel", !failed, false);
    }
    let (fn_t, fn_e, fp_t, fp_e) = cal.observations("judge_panel").unwrap();
    assert_eq!(fn_t, 40_000);
    assert_eq!(fp_t, 40_000);
    assert!(fn_e > 3_000 && fn_e < 5_000, "fn events {fn_e}");
    assert!(fp_e > 1_200 && fp_e < 2_000, "fp events {fp_e}");
    let fn_mean = cal.fn_rate_mean("judge_panel").unwrap();
    let fn_upper = cal.fn_rate_upper("judge_panel").unwrap();
    assert!((fn_mean - 0.10).abs() < 0.01, "fn mean {fn_mean}");
    assert!(
        fn_upper > 0.10 && fn_upper < fn_mean + 0.02,
        "fn upper {fn_upper}"
    );
    let fp_mean = cal.fp_rate_mean("judge_panel").unwrap();
    let fp_upper = cal.fp_rate_upper("judge_panel").unwrap();
    assert!((fp_mean - 0.04).abs() < 0.01, "fp mean {fp_mean}");
    assert!(
        fp_upper > 0.04 && fp_upper < fp_mean + 0.02,
        "fp upper {fp_upper}"
    );
    // More evidence tightens the bound toward the mean.
    let mut sparse = TierCalibrator::new(0.95).unwrap();
    for _ in 0..10 {
        sparse.record_outcome("judge_panel", false, true);
    }
    assert!(sparse.fn_rate_upper("judge_panel").unwrap() > fn_upper);
}

#[test]
fn calibrator_apply_to_replaces_rates_with_bounds() {
    let policy = three_tier_policy();
    let mut cal = TierCalibrator::new(0.95).unwrap();
    // Drive judge_panel's fn posterior up: 30 passes in 100 bad.
    for i in 0..100 {
        cal.record_outcome("judge_panel", i < 30, true);
        cal.record_outcome("judge_panel", i < 10, false);
    }
    let applied = cal.apply_to(&policy).unwrap();
    let judge = &applied.tiers()[1];
    assert!((judge.fn_rate - cal.fn_rate_upper("judge_panel").unwrap()).abs() < 1e-9);
    assert!((judge.fp_rate - cal.fp_rate_upper("judge_panel").unwrap()).abs() < 1e-9);
    // The calibrated fn bound exceeds the nominal 0.08 here:
    // 30% observed against a 95% bound cannot stay at 0.08.
    assert!(judge.fn_rate > 0.08);
    // Unknown tiers keep nominal rates.
    assert_eq!(applied.tiers()[0].fn_rate, 0.30);
    assert_eq!(applied.tiers()[2].fp_rate, 0.005);
    // Bounds are valid tier rates.
    for t in applied.tiers() {
        assert!(t.fn_rate > 0.0 && t.fn_rate < 1.0);
        assert!(t.fp_rate > 0.0 && t.fp_rate < 1.0);
    }
}

#[test]
fn calibrator_snapshot_roundtrip_and_fuzz() {
    let mut cal = TierCalibrator::with_prior(0.9, 2.0, 3.0).unwrap();
    let mut state = 7_u64;
    for i in 0..500 {
        let bad = uniform(&mut state) < 0.4;
        cal.record_outcome(
            if i % 2 == 0 { "lint" } else { "judge_panel" },
            uniform(&mut state) < 0.5,
            bad,
        );
    }
    let bytes = cal.to_bytes();
    let back = TierCalibrator::from_bytes(&bytes).unwrap();
    assert_eq!(cal, back);
    // 10,000 mutations: never panics, and any Ok result
    // re-serializes and re-parses to itself.
    let mut state = 99_u64;
    for _ in 0..10_000 {
        let mut mutated = bytes.clone();
        let n_mut = 1 + (splitmix(&mut state) % 4) as usize;
        for _ in 0..n_mut {
            let pos = (splitmix(&mut state) as usize) % mutated.len();
            mutated[pos] = splitmix(&mut state) as u8;
        }
        if let Ok(parsed) = TierCalibrator::from_bytes(&mutated) {
            let again = TierCalibrator::from_bytes(&parsed.to_bytes()).unwrap();
            assert_eq!(parsed, again);
        }
    }
    assert!(TierCalibrator::from_bytes(&bytes[..10]).is_err());
}

// ---------------------------------------------------------------------
// CapacitySolver
// ---------------------------------------------------------------------

fn caps() -> BTreeMap<String, f64> {
    // Jointly feasible with margin on the test batches,
    // verified against the cold one-shot solve across the full
    // drift stream. Tighter pairs are jointly infeasible there:
    // capping judge_panel pushes routing into human_audit and
    // vice versa, and the step-shaped rates leave gaps in the
    // joint feasible set (judge 0.35 with human 0.12 has a
    // joint minimum judge rate of 0.355).
    BTreeMap::from([
        ("judge_panel".to_owned(), 0.45),
        ("human_audit".to_owned(), 0.20),
    ])
}

/// A rolling window over an evolving posterior population:
/// each step drops the oldest twentieth of the pool and draws
/// replacements around a slowly drifting centre. This is the
/// stream a capacity solver is re-run over in deployment (a
/// re-solve after each small batch of new decisions), and
/// consecutive windows share most of their mass, so the
/// shadow-price fixed point moves smoothly.
struct RollingStream {
    state: u64,
    pool: Vec<f64>,
    centre: f64,
}

impl RollingStream {
    fn new(seed: u64, n: usize, centre: f64, spread: f64) -> Self {
        let mut state = seed;
        let pool = (0..n)
            .map(|_| (centre + (uniform(&mut state) - 0.5) * spread).clamp(0.0, 1.0))
            .collect();
        Self {
            state,
            pool,
            centre,
        }
    }

    fn next_batch(&mut self, drift: f64, spread: f64) -> Vec<f64> {
        self.centre += drift;
        let turnover = self.pool.len() / 20;
        self.pool.drain(..turnover);
        for _ in 0..turnover {
            let p = (self.centre + (uniform(&mut self.state) - 0.5) * spread).clamp(0.0, 1.0);
            self.pool.push(p);
        }
        self.pool.clone()
    }
}

#[test]
fn warm_solver_matches_cold_on_drifting_stream() {
    let policy = three_tier_policy();
    let caps = caps();
    let mut stream = RollingStream::new(0x5150, 400, 0.55, 0.55);
    let mut warm = CapacitySolver::new(&policy, &caps).unwrap();
    for step in 0..24 {
        let posteriors = stream.next_batch(0.006, 0.55);
        let (warm_pol, warm_mu) = warm.solve(&posteriors).unwrap();
        let (cold_pol, cold_mu) = policy
            .with_capacity_shadow_prices(&posteriors, &caps)
            .unwrap();
        // The warm contract: feasible, never under-surcharged,
        // and conservative over the cold fixed point by at
        // most the standoff. The standing path overshoots by
        // at most the bracket width (5e-5) plus the standoff
        // max(0.04 * mu, 0.05) below the bracket's lower end,
        // and freshly bisected paths overshoot by at most the
        // bracket width, so one bound covers every path (the
        // cold bracket after 44 steps is below 1e-9 wide).
        for (id, mu) in &warm_mu {
            let cold = cold_mu[id];
            assert!(
                *mu >= cold - 1e-9 && mu - cold <= (0.04 * *mu).max(0.05) + 1e-4,
                "step {step} tier {id}: warm mu {mu} vs cold {cold}"
            );
        }
        let warm_rates = warm_pol.expected_tier_rates(&posteriors).unwrap();
        let cold_rates = cold_pol.expected_tier_rates(&posteriors).unwrap();
        for (id, cap) in &caps {
            assert!(
                warm_rates[id] <= cap + 1e-5,
                "step {step} {id} rate {}",
                warm_rates[id]
            );
            assert!(
                warm_rates[id] >= cold_rates[id] - 0.03,
                "step {step} {id}: warm rate {} vs cold {}",
                warm_rates[id],
                cold_rates[id]
            );
        }
    }
}

#[test]
fn warm_solver_uses_tenfold_fewer_evaluations_on_stream() {
    let policy = three_tier_policy();
    let caps = caps();
    let mut stream = RollingStream::new(0x777, 400, 0.50, 0.55);
    // 30 rolling batches. Cold: a fresh solver per batch.
    // Warm: one persistent solver.
    let mut cold_evals = 0_u64;
    let mut warm = CapacitySolver::new(&policy, &caps).unwrap();
    for _step in 0..30 {
        let posteriors = stream.next_batch(0.006, 0.55);
        let mut cold = CapacitySolver::new(&policy, &caps).unwrap();
        cold.solve(&posteriors).unwrap();
        cold_evals += cold.evaluations();
        warm.solve(&posteriors).unwrap();
    }
    let warm_evals = warm.evaluations();
    println!("stream evaluations: cold {cold_evals}, warm {warm_evals}");
    assert!(
        warm_evals * 10 < cold_evals,
        "warm {warm_evals} vs cold {cold_evals}"
    );
}

#[test]
fn solver_reset_restores_cold_behaviour_and_errors_match() {
    let policy = three_tier_policy();
    let caps = caps();
    let mut state = 0x5150_u64;
    let posteriors = batch(&mut state, 400, 0.55, 0.55);
    let mut solver = CapacitySolver::new(&policy, &caps).unwrap();
    let (_, mu1) = solver.solve(&posteriors).unwrap();
    solver.reset();
    assert!(solver.surcharges().values().all(|&m| m == 0.0));
    let (_, mu2) = solver.solve(&posteriors).unwrap();
    assert_eq!(mu1, mu2);
    // Jointly infeasible caps error identically, cold and
    // warm: judge 0.35 with human 0.12 has a joint minimum
    // judge rate of 0.355 on this batch (each cap is feasible
    // alone), so the coordinate solve's final verification
    // fires on both paths.
    let tight = BTreeMap::from([
        ("judge_panel".to_owned(), 0.35),
        ("human_audit".to_owned(), 0.12),
    ]);
    let err = policy.with_capacity_shadow_prices(&posteriors, &tight);
    assert!(matches!(err, Err(ChowError::InfeasibleCapacity { .. })));
    let mut tight_solver = CapacitySolver::new(&policy, &tight).unwrap();
    assert!(matches!(
        tight_solver.solve(&posteriors),
        Err(ChowError::InfeasibleCapacity { .. })
    ));
    // Warm path: a trivial first solve marks the solver warm,
    // then the same batch goes through the warm path and must
    // error the same way.
    let mut solver2 = CapacitySolver::new(&policy, &tight).unwrap();
    solver2.solve(&[]).unwrap();
    let res = solver2.solve(&posteriors);
    assert!(matches!(res, Err(ChowError::InfeasibleCapacity { .. })));
}

#[test]
fn solver_validation_matches_one_shot() {
    let policy = three_tier_policy();
    let bad_caps = BTreeMap::from([("ghost".to_owned(), 0.5)]);
    assert!(matches!(
        CapacitySolver::new(&policy, &bad_caps),
        Err(ChowError::UnknownTierId(_))
    ));
    let bad_rate = BTreeMap::from([("lint".to_owned(), 1.5)]);
    assert!(matches!(
        CapacitySolver::new(&policy, &bad_rate),
        Err(ChowError::InvalidCapacityRate { .. })
    ));
    let mut solver = CapacitySolver::new(&policy, &caps()).unwrap();
    assert!(matches!(
        solver.solve(&[0.5, 1.5]),
        Err(ChowError::InvalidPosterior(_))
    ));
    // Empty batch: trivially solved, zero surcharges.
    let (pol, mu) = solver.solve(&[]).unwrap();
    assert!(mu.values().all(|&m| m == 0.0));
    assert_eq!(pol.tiers().len(), 3);
}

fn single_tier_policy(min_audit: f64, max_audit: f64) -> LadderPolicy {
    LadderPolicy::new(
        vec![VerificationTier::new("lint", 1.0, 0.30, 0.05).unwrap()],
        100.0,
        400.0,
        0.0,
        0.11,
        min_audit,
        max_audit,
    )
    .unwrap()
}

#[test]
fn warm_solve_terminates_at_huge_fixed_point() {
    // Red team repro: at a fixed point near 1e12 one f64 ulp
    // exceeds the warm bisection tolerance, and an unguarded
    // bracket loop spins forever on the second (warm) solve.
    let policy = single_tier_policy(0.0, 1.0);
    let caps = BTreeMap::from([("lint".to_owned(), 4.4e-15)]);
    let mut solver = CapacitySolver::new(&policy, &caps).unwrap();
    let batch_a = vec![0.9999_f64; 64];
    let batch_b = vec![0.99995_f64; 64];
    let (pol_a, _) = solver.solve(&batch_a).unwrap();
    assert!(pol_a.expected_tier_rates(&batch_a).unwrap()["lint"] <= 4.4e-15 + 1e-5);
    let (pol_b, mu_b) = solver.solve(&batch_b).unwrap();
    assert!(pol_b.expected_tier_rates(&batch_b).unwrap()["lint"] <= 4.4e-15 + 1e-5);
    assert!(
        mu_b["lint"] > 1.0e11,
        "fixed point should be huge: {mu_b:?}"
    );
}

#[test]
fn infeasible_batch_does_not_poison_solver() {
    // Red team repro: an InfeasibleCapacity error used to
    // leave the hi-bound surcharge in place, corrupting every
    // later solve until reset. The transactional solve must
    // restore the pre-call state exactly.
    let policy = single_tier_policy(0.02, 0.35);
    let caps = BTreeMap::from([("lint".to_owned(), 0.01)]);
    // Posteriors at the verify band's lower edge: the tier's
    // uncapped rate is 1.0 there, and a surcharge of about 8
    // pushes the band past the batch into abstention, so the
    // cap is feasible. (At 0.90 the batch would sit in the
    // trust regime, where the 0.02 audit floor alone exceeds
    // the 0.01 cap and nothing is feasible. At 0.50 the noisy
    // tier is worthless and the rate is already 0.)
    let feasible = vec![0.60_f64; 400];
    let infeasible = vec![0.9995_f64; 400];

    // Bracket cached variant.
    let mut solver = CapacitySolver::new(&policy, &caps).unwrap();
    let (_, mu_first) = solver.solve(&feasible).unwrap();
    assert!(mu_first["lint"] > 0.0);
    let err = solver.solve(&infeasible).unwrap_err();
    assert!(matches!(err, ChowError::InfeasibleCapacity { .. }));
    assert_eq!(solver.surcharges(), mu_first, "state must roll back");
    let (_, mu_again) = solver.solve(&feasible).unwrap();
    assert_eq!(mu_again, mu_first);

    // No-bracket variant: abstain batch first (mu stays 0).
    // The comparison twin follows the identical call sequence
    // minus the error, since a warm-path result need not equal
    // a fresh cold solve bit for bit.
    let mut solver2 = CapacitySolver::new(&policy, &caps).unwrap();
    let mut twin = CapacitySolver::new(&policy, &caps).unwrap();
    let abstain = vec![0.0_f64; 400];
    let (_, mu_zero) = solver2.solve(&abstain).unwrap();
    twin.solve(&abstain).unwrap();
    assert_eq!(mu_zero["lint"], 0.0);
    assert!(solver2.solve(&infeasible).is_err());
    assert_eq!(solver2.surcharges()["lint"], 0.0);
    let (_, mu_after) = solver2.solve(&feasible).unwrap();
    let (_, mu_twin) = twin.solve(&feasible).unwrap();
    assert_eq!(mu_after, mu_twin);
}

#[test]
fn empty_batch_is_a_no_op() {
    let policy = three_tier_policy();
    let caps = caps();
    let mut solver = CapacitySolver::new(&policy, &caps).unwrap();
    let (_, mu_empty) = solver.solve(&[]).unwrap();
    assert!(mu_empty.values().all(|&m| m == 0.0));
    // The first real solve still runs the cold path: its
    // evaluation count equals a fresh solver's on the same
    // batch.
    let batch = RollingStream::new(0x5150, 400, 0.55, 0.55).next_batch(0.006, 0.55);
    let mut fresh = CapacitySolver::new(&policy, &caps).unwrap();
    let (_, mu_fresh) = fresh.solve(&batch).unwrap();
    let (_, mu_solver) = solver.solve(&batch).unwrap();
    assert_eq!(solver.evaluations(), fresh.evaluations());
    assert_eq!(mu_solver, mu_fresh);
    // On a used solver an empty batch returns the standing
    // surcharges and changes nothing.
    let (_, mu_empty2) = solver.solve(&[]).unwrap();
    assert_eq!(mu_empty2, mu_solver);
}

#[test]
fn calibrator_serde_rejects_invalid_state() {
    let bad_events = r#"{"credibility":0.95,"prior_alpha":1.0,"prior_beta":1.0,
        "tiers":{"t":{"fn_trials":5,"fn_events":10,"fp_trials":0,"fp_events":0}}}"#;
    assert!(serde_json::from_str::<TierCalibrator>(bad_events).is_err());
    let bad_cred = r#"{"credibility":-1.0,"prior_alpha":1.0,"prior_beta":1.0,"tiers":{}}"#;
    assert!(serde_json::from_str::<TierCalibrator>(bad_cred).is_err());
    let bad_prior = r#"{"credibility":0.95,"prior_alpha":-2.0,"prior_beta":1.0,"tiers":{}}"#;
    assert!(serde_json::from_str::<TierCalibrator>(bad_prior).is_err());

    let mut cal = TierCalibrator::new(0.95).unwrap();
    cal.record_outcome("t", true, true);
    cal.record_outcome("t", false, false);
    let json = serde_json::to_string(&cal).unwrap();
    let restored: TierCalibrator = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.observations("t"), cal.observations("t"));
    assert_eq!(restored.fn_rate_upper("t"), cal.fn_rate_upper("t"));
}

#[test]
fn calibrator_from_bytes_crafted_id_len_and_ceiling_counts() {
    // Crafted id_len near u64::MAX must error, never panic
    // (the length arithmetic runs in u64 space).
    let mut buf = Vec::new();
    buf.extend_from_slice(b"TC01");
    buf.extend_from_slice(&0.95_f64.to_le_bytes());
    buf.extend_from_slice(&1.0_f64.to_le_bytes());
    buf.extend_from_slice(&1.0_f64.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    buf.extend_from_slice(&u64::MAX.to_le_bytes());
    buf.extend_from_slice(&[0_u8; 64]);
    assert!(TierCalibrator::from_bytes(&buf).is_err());

    // Counts at the u64 ceiling parse, and recording one more
    // outcome saturates instead of panicking.
    let mut buf2 = Vec::new();
    buf2.extend_from_slice(b"TC01");
    buf2.extend_from_slice(&0.95_f64.to_le_bytes());
    buf2.extend_from_slice(&1.0_f64.to_le_bytes());
    buf2.extend_from_slice(&1.0_f64.to_le_bytes());
    buf2.extend_from_slice(&1_u64.to_le_bytes());
    buf2.extend_from_slice(&1_u64.to_le_bytes());
    buf2.extend_from_slice(b"t");
    buf2.extend_from_slice(&u64::MAX.to_le_bytes());
    buf2.extend_from_slice(&0_u64.to_le_bytes());
    buf2.extend_from_slice(&0_u64.to_le_bytes());
    buf2.extend_from_slice(&0_u64.to_le_bytes());
    let mut cal = TierCalibrator::from_bytes(&buf2).unwrap();
    cal.record_outcome("t", true, true);
    assert_eq!(cal.observations("t"), Some((u64::MAX, 1, 0, 0)));
}

#[test]
fn huge_prior_is_rejected() {
    // Priors above the 1e15 ceiling overflow the quantile
    // machinery's intermediates and used to collapse the
    // bound to ~0, the unsafe direction, silently.
    assert!(matches!(
        TierCalibrator::with_prior(0.95, 1e308, 1.0),
        Err(ChowError::InvalidBetaPrior { .. })
    ));
    assert!(matches!(
        TierCalibrator::with_prior(0.95, 1.0, 1e308),
        Err(ChowError::InvalidBetaPrior { .. })
    ));
}
