//! Phase 1 correctness oracles for chow (brief §5, gates G1–G4).
//!
//! * The single-shot frontier is the exact upper envelope of the
//!   abstain line, the trust line, and each tier's branch-best
//!   value (recomputed from Bayes posteriors over pass/fail
//!   branches) — checked on 10,000 random ladders (G1/G2).
//! * The Bellman cascade dominates the single-shot frontier
//!   pointwise, equals it exactly for a one-tier ladder, and its
//!   one-step recursion is reproduced through suffix policies.
//! * Capacity shadow prices satisfy the Lagrangian conditions:
//!   capped rates hold, surcharges are non-negative, vanish on
//!   uncapped tiers, and complementary slackness holds.
//! * `from_bytes` survives a 10,000-mutation fuzz without
//!   panicking (G3); test counts satisfy G4.

use chow::{LadderPolicy, Regime, VerificationTier};
use std::collections::BTreeMap;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.f64() * (hi - lo)
    }
}

fn rand_tier(rng: &mut Rng, id: &str) -> VerificationTier {
    VerificationTier::new(
        id.to_string(),
        rng.range(0.05, 3.0),
        rng.range(0.0, 0.45),
        rng.range(0.0, 0.45),
    )
    .unwrap()
}

fn rand_policy(rng: &mut Rng, n_tiers: usize) -> LadderPolicy {
    let tiers: Vec<VerificationTier> = (0..n_tiers)
        .map(|i| rand_tier(rng, &format!("t{i}")))
        .collect();
    LadderPolicy::new(
        tiers,
        rng.range(1.0, 20.0),
        rng.range(1.0, 20.0),
        rng.range(-2.0, 2.0),
        rng.range(0.05, 0.95),
        rng.range(0.0, 0.05),
        rng.range(0.2, 1.0),
    )
    .unwrap()
}

/// Branch-best single-shot value of one tier at posterior `p`:
/// pay the cost, then take the better of trust/abstain on each
/// branch, weighted by the branch probabilities.
fn tier_branch_best(pol: &LadderPolicy, tier: &VerificationTier, p: f64) -> f64 {
    let (alpha, beta) = (tier.fp_rate, tier.fn_rate);
    let (u, l, a) = (pol.upside(), pol.loss(), pol.abstain_value());
    let p_pass = p * (1.0 - alpha) + (1.0 - p) * beta;
    let p_fail = 1.0 - p_pass;
    let pass_best = (p * (1.0 - alpha) * u - (1.0 - p) * beta * l).max(p_pass * a);
    let fail_best = (p * alpha * u - (1.0 - p) * (1.0 - beta) * l).max(p_fail * a);
    -tier.cost + pass_best + fail_best
}

fn independent_single_shot(pol: &LadderPolicy, p: f64) -> f64 {
    let mut best = pol
        .abstain_value()
        .max(-pol.loss() + (pol.upside() + pol.loss()) * p);
    for t in pol.tiers() {
        best = best.max(tier_branch_best(pol, t, p));
    }
    best
}

fn frontier_value_at(pol: &LadderPolicy, cascade: bool, p: f64) -> f64 {
    let f = if cascade {
        pol.cascade_thresholds()
    } else {
        pol.thresholds()
    };
    for iv in &f.intervals {
        if p >= iv.p_low && (p < iv.p_high || (p == 1.0 && iv.p_high == 1.0)) {
            return iv.intercept + iv.slope * p;
        }
    }
    panic!("no interval covers p={p}");
}

#[test]
fn frontier_matches_grid_argmax_on_10000_ladders() {
    let mut rng = Rng(0xC404);
    for case in 0..10_000u32 {
        let k = 1 + (rng.next_u64() % 3) as usize;
        let pol = rand_policy(&mut rng, k);
        for gi in 0..=10 {
            let p = gi as f64 / 10.0;
            let got = frontier_value_at(&pol, false, p);
            let want = independent_single_shot(&pol, p);
            let scale = 1.0 + want.abs();
            assert!(
                (got - want).abs() <= 1e-9 * scale,
                "case {case} p={p}: frontier {got} vs independent {want}"
            );
        }
    }
}

#[test]
fn frontier_tiles_unit_interval_and_decide_agrees() {
    let mut rng = Rng(0xCA5E);
    for _ in 0..300 {
        let pol = rand_policy(&mut rng, 3);
        let f = pol.thresholds();
        assert_eq!(f.intervals.first().unwrap().p_low, 0.0);
        assert_eq!(f.intervals.last().unwrap().p_high, 1.0);
        for w in f.intervals.windows(2) {
            assert_eq!(w[0].p_high, w[1].p_low, "intervals must tile");
        }
        assert!((f.chow_threshold - pol.chow_threshold()).abs() < 1e-15);
        for gi in 0..=20 {
            let p = gi as f64 / 20.0;
            let seed = rng.next_u64();
            let d = pol.decide(p, seed).unwrap();
            match d.regime {
                Regime::Abstain => {
                    assert!((d.expected_value - pol.abstain_value()).abs() < 1e-12);
                }
                Regime::Verify => {
                    let tier = pol
                        .tiers()
                        .iter()
                        .find(|t| t.id == d.tier_id.as_deref().unwrap())
                        .unwrap();
                    let want = tier_branch_best(&pol, tier, p);
                    assert!((d.expected_value - want).abs() <= 1e-9 * (1.0 + want.abs()));
                    assert_eq!(d.audit_probability, 1.0);
                }
                Regime::Trust => {
                    let want = p * pol.upside() - (1.0 - p) * pol.loss();
                    assert!((d.expected_value - want).abs() < 1e-12);
                    assert!((d.audit_probability - pol.spot_audit_probability(p)).abs() < 1e-15);
                }
                Regime::SpotAudit => {
                    // Cheapest usable tier; realized iff the SplitMix64 draw < q*(p).
                    let q = pol.spot_audit_probability(p);
                    assert!(chow::uniform_unit_f64(seed) < q);
                    assert!(d.is_spot_audit);
                    let tier = pol
                        .tiers()
                        .iter()
                        .find(|t| t.id == d.tier_id.as_deref().unwrap())
                        .unwrap();
                    let p_fail = p * tier.fp_rate + (1.0 - p) * (1.0 - tier.fn_rate);
                    let want = -tier.cost + p * (1.0 - tier.fp_rate) * pol.upside()
                        - (1.0 - p) * tier.fn_rate * pol.loss()
                        + p_fail * pol.abstain_value();
                    assert!((d.expected_value - want).abs() <= 1e-9 * (1.0 + want.abs()));
                }
            }
        }
    }
}

#[test]
fn cascade_dominates_single_shot_and_single_tier_identity() {
    let mut rng = Rng(0xBE11);
    for _ in 0..300 {
        let pol = rand_policy(&mut rng, 3);
        for gi in 0..=20 {
            let p = gi as f64 / 20.0;
            let cas = frontier_value_at(&pol, true, p);
            let ss = frontier_value_at(&pol, false, p);
            assert!(
                cas >= ss - 1e-9,
                "cascade {cas} < single-shot {ss} at p={p}"
            );
            let d = pol.decide_cascade(p).unwrap();
            assert!((d.expected_value - cas).abs() <= 1e-9 * (1.0 + cas.abs()));
            assert!((d.single_shot_gain - (cas - ss).max(0.0)).abs() <= 1e-9 * (1.0 + cas.abs()));
        }
    }
    // One tier: inspecting once then deciding terminally IS the
    // single-shot tier value, so the cascade adds nothing.
    for _ in 0..200 {
        let pol = rand_policy(&mut rng, 1);
        for gi in 0..=20 {
            let p = gi as f64 / 20.0;
            let cas = frontier_value_at(&pol, true, p);
            let ss = frontier_value_at(&pol, false, p);
            assert!(
                (cas - ss).abs() <= 1e-9 * (1.0 + ss.abs()),
                "single-tier cascade {cas} != single-shot {ss} at p={p}"
            );
        }
    }
    // Appending a tier never hurts the cascade (skip is free).
    for _ in 0..200 {
        let base = rand_policy(&mut rng, 2);
        let mut tiers = base.tiers().to_vec();
        tiers.push(rand_tier(&mut rng, "extra"));
        let ext = LadderPolicy::new(
            tiers,
            base.upside(),
            base.loss(),
            base.abstain_value(),
            base.asr_prior(),
            base.min_audit_rate(),
            base.max_audit_rate(),
        )
        .unwrap();
        for gi in 0..=10 {
            let p = gi as f64 / 10.0;
            assert!(
                frontier_value_at(&ext, true, p) >= frontier_value_at(&base, true, p) - 1e-9,
                "extra tier hurt the cascade at p={p}"
            );
        }
    }
}

#[test]
fn cascade_recursion_via_suffix_policies() {
    let mut rng = Rng(0x50FF);
    let mut checked = 0usize;
    for _ in 0..400 {
        let pol = rand_policy(&mut rng, 3);
        for gi in 1..20 {
            let p = gi as f64 / 20.0;
            let d = pol.decide_cascade(p).unwrap();
            if d.regime != Regime::Verify {
                continue;
            }
            let k = pol
                .tiers()
                .iter()
                .position(|t| t.id == d.tier_id.as_deref().unwrap())
                .unwrap();
            let tier = &pol.tiers()[k];
            // Posteriors are exact Bayes updates.
            let pp = pol.update_posterior(p, &tier.id, true).unwrap();
            let pf = pol.update_posterior(p, &tier.id, false).unwrap();
            assert!((d.pass_posterior.unwrap() - pp).abs() < 1e-15);
            assert!((d.fail_posterior.unwrap() - pf).abs() < 1e-15);
            // The continuation is the cascade of the suffix tiers[k+1..].
            let suffix = LadderPolicy::new(
                pol.tiers()[k + 1..].to_vec(),
                pol.upside(),
                pol.loss(),
                pol.abstain_value(),
                pol.asr_prior(),
                pol.min_audit_rate(),
                pol.max_audit_rate(),
            )
            .unwrap();
            let sf = suffix.cascade_thresholds();
            let seg_at = |p: f64| {
                sf.intervals
                    .iter()
                    .find(|iv| p >= iv.p_low && (p < iv.p_high || (p == 1.0 && iv.p_high == 1.0)))
                    .unwrap()
            };
            let sp = seg_at(pp);
            let sfl = seg_at(pf);
            assert_eq!(d.pass_next_regime.unwrap(), sp.regime);
            assert_eq!(d.pass_next_tier_id.clone(), sp.tier_id.clone());
            assert_eq!(d.fail_next_regime.unwrap(), sfl.regime);
            assert_eq!(d.fail_next_tier_id.clone(), sfl.tier_id.clone());
            // Inspecting tier k now and continuing optimally is one
            // candidate of the cascade, so its value lower-bounds
            // the cascade value.
            let p_pass = p * (1.0 - tier.fp_rate) + (1.0 - p) * tier.fn_rate;
            let inspect = -tier.cost
                + p_pass * (sp.intercept + sp.slope * pp)
                + (1.0 - p_pass) * (sfl.intercept + sfl.slope * pf);
            assert!(
                d.expected_value >= inspect - 1e-9 * (1.0 + inspect.abs()),
                "cascade {} below inspect-at-{k} value {inspect}",
                d.expected_value
            );
            checked += 1;
        }
    }
    assert!(checked > 500, "recursion oracle too thin: {checked}");
}

#[test]
fn capacity_shadow_prices_lagrangian_and_slackness() {
    let mut rng = Rng(0x1A6);
    for case in 0..120 {
        let pol = rand_policy(&mut rng, 2);
        let posteriors: Vec<f64> = (0..200).map(|_| rng.f64()).collect();
        let rates0 = pol.expected_tier_rates(&posteriors).unwrap();
        // Cross-check expected rates against decide() accounting:
        // Verify counts 1, Trust/SpotAudit contribute q*(p) to the
        // cheapest tier.
        let cheapest = pol
            .tiers()
            .iter()
            .enumerate()
            .filter(|(_, t)| t.fn_rate < 1.0)
            .min_by(|a, b| a.1.cost.total_cmp(&b.1.cost))
            .map(|(i, _)| pol.tiers()[i].id.clone());
        let mut sim: BTreeMap<String, f64> =
            pol.tiers().iter().map(|t| (t.id.clone(), 0.0)).collect();
        for (i, &p) in posteriors.iter().enumerate() {
            let d = pol.decide(p, 7_000 + i as u64).unwrap();
            match d.regime {
                Regime::Verify => *sim.get_mut(d.tier_id.as_ref().unwrap()).unwrap() += 1.0,
                Regime::Trust | Regime::SpotAudit => {
                    if let Some(c) = &cheapest {
                        *sim.get_mut(c).unwrap() += d.audit_probability;
                    }
                }
                Regime::Abstain => {}
            }
        }
        for (tid, r) in &rates0 {
            let s = sim[tid] / posteriors.len() as f64;
            assert!((r - s).abs() < 1e-12, "rate mismatch {tid}: {r} vs sim {s}");
        }
        // Cap the busier tier.
        let (cap_tid, cap_rate) = rates0.iter().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        if *cap_rate <= 0.06 {
            continue;
        }
        let cap = cap_rate * 0.5;
        let mut caps = BTreeMap::new();
        caps.insert(cap_tid.clone(), cap);
        let (pol2, mus) = pol.with_capacity_shadow_prices(&posteriors, &caps).unwrap();
        let rates = pol2.expected_tier_rates(&posteriors).unwrap();
        for (tid, &mu) in &mus {
            assert!(mu >= 0.0, "negative shadow price {mu}");
            if tid != cap_tid {
                assert_eq!(mu, 0.0, "uncapped tier carries a surcharge");
            }
            let orig = pol.tiers().iter().find(|t| &t.id == tid).unwrap();
            let adj = pol2.tiers().iter().find(|t| &t.id == tid).unwrap();
            assert!((adj.cost - (orig.cost + mu)).abs() < 1e-12);
        }
        let r = rates[cap_tid];
        assert!(r <= cap + 1e-5, "case {case}: capped rate {r} > cap {cap}");
        // Minimality (the discrete-regime form of complementary
        // slackness): routing rates jump discontinuously in mu, so
        // no mu may achieve the cap exactly; instead, any strictly
        // smaller surcharge must violate the cap.
        let mu = mus[cap_tid];
        if mu > 0.0 {
            let eps = (mu * 1e-6).max(1e-9);
            let mut tiers: Vec<VerificationTier> = pol.tiers().to_vec();
            let idx = tiers.iter().position(|t| &t.id == cap_tid).unwrap();
            tiers[idx].cost += mu - eps;
            let smaller = LadderPolicy::new(
                tiers,
                pol.upside(),
                pol.loss(),
                pol.abstain_value(),
                pol.asr_prior(),
                pol.min_audit_rate(),
                pol.max_audit_rate(),
            )
            .unwrap();
            let r_smaller = smaller.expected_tier_rates(&posteriors).unwrap()[cap_tid];
            assert!(
                r_smaller > cap,
                "case {case}: mu {mu} not minimal, mu-eps gives rate {r_smaller} <= cap {cap}"
            );
        }
    }
}

#[test]
fn posterior_bayes_and_closed_forms() {
    let mut rng = Rng(0xBA7E);
    for _ in 0..1_000 {
        let pol = rand_policy(&mut rng, 2);
        let p = rng.f64();
        let t = &pol.tiers()[0];
        let pp = pol.update_posterior(p, &t.id, true).unwrap();
        let want_pp = {
            let pp_ = p * (1.0 - t.fp_rate) + (1.0 - p) * t.fn_rate;
            if pp_ > 0.0 {
                (p * (1.0 - t.fp_rate) / pp_).clamp(0.0, 1.0)
            } else {
                p
            }
        };
        assert!((pp - want_pp).abs() < 1e-15);
        // Sequential Bayes updates commute across tiers/outcomes.
        let t2 = &pol.tiers()[1];
        let a = pol
            .update_posterior(pol.update_posterior(p, &t.id, true).unwrap(), &t2.id, false)
            .unwrap();
        let b = pol
            .update_posterior(pol.update_posterior(p, &t2.id, false).unwrap(), &t.id, true)
            .unwrap();
        assert!(
            (a - b).abs() < 1e-12,
            "Bayes updates must commute: {a} vs {b}"
        );
        // Chow threshold closed form.
        let want_ct =
            ((pol.loss() + pol.abstain_value()) / (pol.upside() + pol.loss())).clamp(0.0, 1.0);
        assert!((pol.chow_threshold() - want_ct).abs() < 1e-15);
        // Stackelberg closed form.
        let (g, pen) = (rng.range(0.1, 10.0), rng.range(0.0, 10.0));
        let q = pol.stackelberg_audit_rate(g, pen, None).unwrap();
        let cheap = pol
            .tiers()
            .iter()
            .filter(|x| x.fn_rate < 1.0)
            .min_by(|x, y| x.cost.total_cmp(&y.cost))
            .unwrap();
        let want_q = (g / ((1.0 - cheap.fn_rate) * (g + pen))).clamp(0.0, 1.0);
        assert!((q - want_q).abs() < 1e-12);
    }
}

#[test]
fn evaluate_frontier_accounting_identities() {
    let mut rng = Rng(0xACC0);
    for _ in 0..60 {
        let pol = rand_policy(&mut rng, 3);
        let n = 120usize;
        let posteriors: Vec<f64> = (0..n).map(|_| rng.f64()).collect();
        let outcomes: Vec<u8> = (0..n).map(|_| (rng.f64() < 0.7) as u8).collect();
        let seeds: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        let rep = pol
            .evaluate_frontier(&posteriors, &outcomes, &seeds)
            .unwrap();
        assert_eq!(rep.n_decisions, n);
        assert!((rep.total_cost - (rep.verification_spend + rep.exploit_loss)).abs() < 1e-6);
        assert!((rep.static_total_cost - rep.static_exploit_loss).abs() < 1e-6);
        assert!(
            (rep.verify_all_total_cost - (rep.verify_all_spend + rep.verify_all_exploit_loss))
                .abs()
                < 1e-6
        );
        assert!((0.0..=1.0).contains(&rep.audit_rate));
        let cap = pol.upside().max(pol.abstain_value()) * n as f64;
        assert!(rep.net_utility <= cap + 1e-6);
        assert!(rep.verify_all_spend > 0.0);
    }
}

#[test]
fn from_bytes_mutation_fuzz_never_panics() {
    let mut rng = Rng(0xF022);
    let pol = rand_policy(&mut rng, 3);
    let orig = pol.to_bytes();
    assert!(LadderPolicy::from_bytes(&orig).is_ok());
    for _ in 0..10_000 {
        let mut mutated = orig.clone();
        let nmut = 1 + (rng.next_u64() % 4) as usize;
        for _ in 0..nmut {
            let pos = (rng.next_u64() as usize) % mutated.len();
            mutated[pos] = rng.next_u64() as u8;
        }
        if rng.f64() < 0.1 && !mutated.is_empty() {
            mutated.truncate((rng.next_u64() as usize) % mutated.len());
        }
        let _ = LadderPolicy::from_bytes(&mutated); // must not panic
    }
}

#[test]
fn validation_errors() {
    let tier = |id: &str| VerificationTier::new(id, 1.0, 0.1, 0.1).unwrap();
    assert!(LadderPolicy::new(vec![tier("a")], 0.0, 1.0, 0.0, 0.5, 0.0, 1.0).is_err());
    assert!(LadderPolicy::new(vec![tier("a")], 1.0, -1.0, 0.0, 0.5, 0.0, 1.0).is_err());
    assert!(LadderPolicy::new(vec![tier("a")], 1.0, 1.0, 0.0, 1.0, 0.0, 1.0).is_err());
    assert!(LadderPolicy::new(vec![tier("a")], 1.0, 1.0, 0.0, 0.5, 0.9, 0.1).is_err());
    assert!(LadderPolicy::new(vec![tier("a"), tier("a")], 1.0, 1.0, 0.0, 0.5, 0.0, 1.0).is_err());
    assert!(VerificationTier::new("x", 0.0, 0.1, 0.1).is_err());
    assert!(VerificationTier::new("x", 1.0, 1.0, 0.1).is_err());
    assert!(VerificationTier::new(" ", 1.0, 0.1, 0.1).is_err());
    let pol = LadderPolicy::new(vec![tier("a")], 5.0, 5.0, 0.0, 0.5, 0.0, 1.0).unwrap();
    assert!(pol.decide(1.5, 0).is_err());
    assert!(pol.decide(f64::NAN, 0).is_err());
    assert!(pol.update_posterior(0.5, "nope", true).is_err());
    assert!(pol.stackelberg_audit_rate(0.0, 1.0, None).is_err());
    let mut caps = BTreeMap::new();
    caps.insert("nope".to_string(), 0.5);
    assert!(pol.with_capacity_shadow_prices(&[0.5], &caps).is_err());
    let mut caps0 = BTreeMap::new();
    caps0.insert("a".to_string(), 0.0);
    assert!(pol.with_capacity_shadow_prices(&[0.5], &caps0).is_err());
    assert!(pol.evaluate_frontier(&[0.5], &[1, 0], &[0]).is_err());
    assert!(pol.evaluate_frontier(&[0.5], &[2], &[0]).is_err());
    assert!(LadderPolicy::from_bytes(&[0u8; 10]).is_err());
    // An empty ladder is legal: frontier is max(abstain, trust).
    let empty = LadderPolicy::new(vec![], 5.0, 5.0, 0.25, 0.5, 0.0, 1.0).unwrap();
    assert_eq!(empty.spot_audit_probability(0.9), 0.0);
    let d = empty.decide(0.99, 0).unwrap();
    assert_eq!(d.regime, Regime::Trust);
}

#[test]
fn snapshot_roundtrip_preserves_policy() {
    let mut rng = Rng(0xDEC0);
    for _ in 0..50 {
        let pol = rand_policy(&mut rng, 3);
        let back = LadderPolicy::from_bytes(&pol.to_bytes()).unwrap();
        assert_eq!(pol, back);
        assert_eq!(pol.thresholds(), back.thresholds());
        assert_eq!(pol.cascade_thresholds(), back.cascade_thresholds());
    }
}
