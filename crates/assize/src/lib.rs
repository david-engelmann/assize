#![forbid(unsafe_code)]
//! Costly state verification ladder and randomized spot-audit scheduler.
//!
//! `assize` solves the single-item Bayes-optimal verification problem over an ordered
//! ladder of noisy inspection tiers ([`VerificationTier`]) together with adversarial
//! randomized spot-audits (`SpotAudit`) in the trust regime.
//!
//! # Quickstart
//!
//! ```rust
//! use assize::{LadderPolicy, Regime, VerificationTier};
//!
//! let tiers = vec![
//!     VerificationTier::new("det_check", 0.80, 0.22, 0.02).unwrap(),
//!     VerificationTier::new("llm_judge", 4.00, 0.07, 0.015).unwrap(),
//!     VerificationTier::new("human_review", 12.50, 0.005, 0.005).unwrap(),
//! ];
//! let policy = LadderPolicy::new(tiers, 65.0, 320.0, 0.0, 0.11, 0.02, 0.35).unwrap();
//!
//! let decision = policy.decide(0.78, 42).unwrap();
//! assert_eq!(decision.regime, Regime::Verify);
//! assert_eq!(decision.tier_id.as_deref(), Some("llm_judge"));
//!
//! let frontier = policy.thresholds();
//! assert_eq!(frontier.intervals.len(), 5);
//! ```

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const TIE_EPS: f64 = 1e-13;
const INTERVAL_EPS: f64 = 1e-12;
const SIGNAL_STREAM_TAG: u64 = 0xd1b5_4a32_d192_ed03;

/// Errors returned by `assize` constructors and evaluation routines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AssizeError {
    #[error("tier id must be non-empty")]
    EmptyTierId,
    #[error("duplicate tier id: {0}")]
    DuplicateTierId(String),
    #[error("invalid cost for tier '{id}': {value} (must be finite and > 0)")]
    InvalidTierCost { id: String, value: f64 },
    #[error("invalid fn_rate for tier '{id}': {value} (must be finite and in [0, 1))")]
    InvalidFnRate { id: String, value: f64 },
    #[error("invalid fp_rate for tier '{id}': {value} (must be finite and in [0, 1))")]
    InvalidFpRate { id: String, value: f64 },
    #[error("invalid upside: {0} (must be finite and > 0)")]
    InvalidUpside(f64),
    #[error("invalid loss: {0} (must be finite and > 0)")]
    InvalidLoss(f64),
    #[error("invalid abstain_value: {0} (must be finite)")]
    InvalidAbstainValue(f64),
    #[error("invalid asr_prior: {0} (must be finite and in [0, 1))")]
    InvalidAsrPrior(f64),
    #[error("invalid audit rate bounds: min={min}, max={max} (must satisfy 0 <= min <= max <= 1)")]
    InvalidAuditRateBounds { min: f64, max: f64 },
    #[error("invalid posterior probability: {0} (must be finite and in [0, 1])")]
    InvalidPosterior(f64),
    #[error("invalid static cutoff: {0} (must be finite and in [0, 1])")]
    InvalidStaticCutoff(f64),
    #[error("invalid outcome at index {index}: {value} (must be 0 or 1)")]
    InvalidOutcome { index: usize, value: u8 },
    #[error(
        "mismatched input slice lengths: posteriors={posteriors}, outcomes={outcomes}, seeds={seeds}"
    )]
    LengthMismatch {
        posteriors: usize,
        outcomes: usize,
        seeds: usize,
    },
}

/// Action regime selected by [`LadderPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    Abstain,
    Verify,
    SpotAudit,
    Trust,
}

impl Regime {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Abstain => "abstain",
            Self::Verify => "verify",
            Self::SpotAudit => "spot_audit",
            Self::Trust => "trust",
        }
    }
}

impl std::fmt::Display for Regime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A noisy, costly verification tier in an inspection ladder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationTier {
    pub id: String,
    pub cost: f64,
    pub fn_rate: f64,
    pub fp_rate: f64,
}

impl VerificationTier {
    /// Construct and validate a verification tier.
    ///
    /// * `cost` > 0
    /// * `fn_rate` = P(pass | Y = 0) in [0, 1)
    /// * `fp_rate` = P(fail | Y = 1) in [0, 1)
    pub fn new(
        id: impl Into<String>,
        cost: f64,
        fn_rate: f64,
        fp_rate: f64,
    ) -> Result<Self, AssizeError> {
        let id = id.into();
        if id.trim().is_empty() {
            return Err(AssizeError::EmptyTierId);
        }
        if !cost.is_finite() || cost <= 0.0 {
            return Err(AssizeError::InvalidTierCost { id, value: cost });
        }
        if !fn_rate.is_finite() || !(0.0..1.0).contains(&fn_rate) {
            return Err(AssizeError::InvalidFnRate { id, value: fn_rate });
        }
        if !fp_rate.is_finite() || !(0.0..1.0).contains(&fp_rate) {
            return Err(AssizeError::InvalidFpRate { id, value: fp_rate });
        }
        Ok(Self {
            id,
            cost,
            fn_rate,
            fp_rate,
        })
    }
}

/// Realized decision returned by [`LadderPolicy::decide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub regime: Regime,
    pub tier_id: Option<String>,
    pub is_spot_audit: bool,
    pub audit_probability: f64,
    pub expected_value: f64,
    pub expected_residual_loss: f64,
}

/// One exact affine segment on the upper-envelope policy frontier over `p in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegimeInterval {
    pub p_low: f64,
    pub p_high: f64,
    pub regime: Regime,
    pub tier_id: Option<String>,
    pub intercept: f64,
    pub slope: f64,
}

/// Exact piecewise-linear regime decomposition over `p in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyFrontier {
    pub intervals: Vec<RegimeInterval>,
    pub breakpoints: Vec<f64>,
    pub chow_threshold: f64,
}

/// Comparative realized simulation summary from [`LadderPolicy::evaluate_frontier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierReport {
    pub n_decisions: usize,
    pub verification_spend: f64,
    pub exploit_loss: f64,
    pub total_cost: f64,
    pub net_utility: f64,
    pub audit_rate: f64,
    pub static_exploit_loss: f64,
    pub static_total_cost: f64,
    pub static_net_utility: f64,
    pub verify_all_spend: f64,
    pub verify_all_exploit_loss: f64,
    pub verify_all_total_cost: f64,
    pub verify_all_net_utility: f64,
}

/// Deterministic SplitMix64 mixer mapping a 64-bit seed to a uniform 64-bit word.
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministically map `seed` to a 53-bit uniform float in `[0.0, 1.0)`.
#[must_use]
pub fn uniform_unit_f64(seed: u64) -> f64 {
    let word = splitmix64(seed);
    ((word >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

#[derive(Debug, Clone, Copy)]
struct TierEval {
    expected_utility: f64,
    residual_loss: f64,
    trust_on_pass: bool,
    trust_on_fail: bool,
}

#[derive(Debug, Clone)]
struct CandidateLine {
    regime: Regime,
    tier_idx: Option<usize>,
    intercept: f64,
    slope: f64,
    priority: usize,
}

/// Multi-tier costly state verification and randomized spot-audit policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LadderPolicy {
    tiers: Vec<VerificationTier>,
    upside: f64,
    loss: f64,
    abstain_value: f64,
    asr_prior: f64,
    min_audit_rate: f64,
    max_audit_rate: f64,
    cheapest_tier_idx: Option<usize>,
    most_thorough_tier_idx: Option<usize>,
}

impl LadderPolicy {
    /// Construct and validate a [`LadderPolicy`].
    pub fn new(
        tiers: Vec<VerificationTier>,
        upside: f64,
        loss: f64,
        abstain_value: f64,
        asr_prior: f64,
        min_audit_rate: f64,
        max_audit_rate: f64,
    ) -> Result<Self, AssizeError> {
        if !upside.is_finite() || upside <= 0.0 {
            return Err(AssizeError::InvalidUpside(upside));
        }
        if !loss.is_finite() || loss <= 0.0 {
            return Err(AssizeError::InvalidLoss(loss));
        }
        if !abstain_value.is_finite() {
            return Err(AssizeError::InvalidAbstainValue(abstain_value));
        }
        if !asr_prior.is_finite() || !(0.0..1.0).contains(&asr_prior) {
            return Err(AssizeError::InvalidAsrPrior(asr_prior));
        }
        if !min_audit_rate.is_finite()
            || !max_audit_rate.is_finite()
            || min_audit_rate < 0.0
            || max_audit_rate > 1.0
            || min_audit_rate > max_audit_rate
        {
            return Err(AssizeError::InvalidAuditRateBounds {
                min: min_audit_rate,
                max: max_audit_rate,
            });
        }

        let mut seen = HashSet::with_capacity(tiers.len());
        for tier in &tiers {
            // Re-validate in case a struct literal was deserialized or mutated.
            VerificationTier::new(&tier.id, tier.cost, tier.fn_rate, tier.fp_rate)?;
            if !seen.insert(tier.id.clone()) {
                return Err(AssizeError::DuplicateTierId(tier.id.clone()));
            }
        }

        // Lowest-cost tier k* with fn_rate < 1 (guaranteed for valid tiers).
        let cheapest_tier_idx = tiers
            .iter()
            .enumerate()
            .filter(|(_, t)| t.fn_rate < 1.0)
            .min_by(|(i_a, a), (i_b, b)| a.cost.total_cmp(&b.cost).then_with(|| i_a.cmp(i_b)))
            .map(|(idx, _)| idx);

        // Lowest false-negative rate tier for verify-all baseline (tie-breaking by higher cost / later index).
        let most_thorough_tier_idx = tiers
            .iter()
            .enumerate()
            .min_by(|(i_a, a), (i_b, b)| {
                a.fn_rate
                    .total_cmp(&b.fn_rate)
                    .then_with(|| b.cost.total_cmp(&a.cost))
                    .then_with(|| i_b.cmp(i_a))
            })
            .map(|(idx, _)| idx);

        Ok(Self {
            tiers,
            upside,
            loss,
            abstain_value,
            asr_prior,
            min_audit_rate,
            max_audit_rate,
            cheapest_tier_idx,
            most_thorough_tier_idx,
        })
    }

    #[must_use]
    pub fn tiers(&self) -> &[VerificationTier] {
        &self.tiers
    }

    #[must_use]
    pub const fn upside(&self) -> f64 {
        self.upside
    }

    #[must_use]
    pub const fn loss(&self) -> f64 {
        self.loss
    }

    #[must_use]
    pub const fn abstain_value(&self) -> f64 {
        self.abstain_value
    }

    #[must_use]
    pub const fn asr_prior(&self) -> f64 {
        self.asr_prior
    }

    #[must_use]
    pub const fn min_audit_rate(&self) -> f64 {
        self.min_audit_rate
    }

    #[must_use]
    pub const fn max_audit_rate(&self) -> f64 {
        self.max_audit_rate
    }

    /// Direct unverified Chow threshold `(loss + abstain_value) / (upside + loss)` clamped to `[0, 1]`.
    #[must_use]
    pub fn chow_threshold(&self) -> f64 {
        ((self.loss + self.abstain_value) / (self.upside + self.loss)).clamp(0.0, 1.0)
    }

    fn eval_tier(&self, tier: &VerificationTier, p: f64) -> TierEval {
        let alpha = tier.fp_rate;
        let beta = tier.fn_rate;
        let p_pass = p * (1.0 - alpha) + (1.0 - p) * beta;
        let p_fail = (1.0 - p_pass).max(0.0);

        let u_pass_trust = if p_pass > 0.0 {
            let post_pass = ((p * (1.0 - alpha)) / p_pass).clamp(0.0, 1.0);
            p_pass * (post_pass * self.upside - (1.0 - post_pass) * self.loss)
        } else {
            0.0
        };
        let u_pass_abstain = p_pass * self.abstain_value;
        let trust_on_pass = u_pass_trust >= u_pass_abstain - TIE_EPS;
        let best_pass = if trust_on_pass {
            u_pass_trust
        } else {
            u_pass_abstain
        };

        let u_fail_trust = if p_fail > 0.0 {
            let post_fail = ((p * alpha) / p_fail).clamp(0.0, 1.0);
            p_fail * (post_fail * self.upside - (1.0 - post_fail) * self.loss)
        } else {
            0.0
        };
        let u_fail_abstain = p_fail * self.abstain_value;
        let trust_on_fail = u_fail_trust >= u_fail_abstain - TIE_EPS;
        let best_fail = if trust_on_fail {
            u_fail_trust
        } else {
            u_fail_abstain
        };

        let expected_utility = -tier.cost + best_pass + best_fail;
        let fail_accept_prob = (if trust_on_pass { beta } else { 0.0 })
            + (if trust_on_fail { 1.0 - beta } else { 0.0 });
        let residual_loss = (1.0 - p) * self.loss * fail_accept_prob;

        TierEval {
            expected_utility,
            residual_loss,
            trust_on_pass,
            trust_on_fail,
        }
    }

    /// Compute the spot-audit probability `q*(p, rho)` when the deterministic action is `Trust`.
    #[must_use]
    pub fn spot_audit_probability(&self, posterior: f64) -> f64 {
        let Some(k_star) = self.cheapest_tier_idx else {
            return 0.0;
        };
        let cost = self.tiers[k_star].cost;
        let adv_loss = self.asr_prior * (1.0 - posterior) * self.loss;
        let raw = adv_loss / (cost + adv_loss);
        raw.clamp(self.min_audit_rate, self.max_audit_rate)
    }

    /// Select the Bayes-optimal action (with deterministic SplitMix64 spot-audit randomization in the trust regime).
    pub fn decide(&self, posterior: f64, rng_seed: u64) -> Result<Decision, AssizeError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(AssizeError::InvalidPosterior(posterior));
        }

        let u_trust = posterior * self.upside - (1.0 - posterior) * self.loss;
        let u_abstain = self.abstain_value;

        let (mut best_regime, mut best_val) = if u_trust >= u_abstain - TIE_EPS {
            (Regime::Trust, u_trust)
        } else {
            (Regime::Abstain, u_abstain)
        };
        let mut best_tier: Option<(usize, TierEval)> = None;

        for (idx, tier) in self.tiers.iter().enumerate() {
            let eval = self.eval_tier(tier, posterior);
            if eval.expected_utility > best_val + TIE_EPS {
                best_val = eval.expected_utility;
                best_regime = Regime::Verify;
                best_tier = Some((idx, eval));
            }
        }

        match best_regime {
            Regime::Abstain => Ok(Decision {
                regime: Regime::Abstain,
                tier_id: None,
                is_spot_audit: false,
                audit_probability: 0.0,
                expected_value: u_abstain,
                expected_residual_loss: 0.0,
            }),
            Regime::Verify => {
                let (idx, eval) = best_tier.expect("best_tier must exist in Verify regime");
                Ok(Decision {
                    regime: Regime::Verify,
                    tier_id: Some(self.tiers[idx].id.clone()),
                    is_spot_audit: false,
                    audit_probability: 1.0,
                    expected_value: eval.expected_utility,
                    expected_residual_loss: eval.residual_loss,
                })
            }
            Regime::Trust => {
                let q_star = self.spot_audit_probability(posterior);
                if q_star > 0.0 {
                    if let Some(k_star) = self.cheapest_tier_idx {
                        let u = uniform_unit_f64(rng_seed);
                        if u < q_star {
                            let tier = &self.tiers[k_star];
                            let p_fail =
                                posterior * tier.fp_rate + (1.0 - posterior) * (1.0 - tier.fn_rate);
                            let spot_ev = -tier.cost
                                + posterior * (1.0 - tier.fp_rate) * self.upside
                                - (1.0 - posterior) * tier.fn_rate * self.loss
                                + p_fail * self.abstain_value;
                            let spot_res_loss = (1.0 - posterior) * tier.fn_rate * self.loss;
                            return Ok(Decision {
                                regime: Regime::SpotAudit,
                                tier_id: Some(tier.id.clone()),
                                is_spot_audit: true,
                                audit_probability: q_star,
                                expected_value: spot_ev,
                                expected_residual_loss: spot_res_loss,
                            });
                        }
                    }
                }
                Ok(Decision {
                    regime: Regime::Trust,
                    tier_id: None,
                    is_spot_audit: false,
                    audit_probability: q_star,
                    expected_value: u_trust,
                    expected_residual_loss: (1.0 - posterior) * self.loss,
                })
            }
            Regime::SpotAudit => unreachable!(),
        }
    }

    /// Compute exact analytical piecewise-linear regime intervals over `p in [0, 1]`.
    #[must_use]
    pub fn thresholds(&self) -> PolicyFrontier {
        let mut lines = Vec::with_capacity(2 + 2 * self.tiers.len());
        // Direct actions have higher priority (smaller number) on exact ties.
        lines.push(CandidateLine {
            regime: Regime::Abstain,
            tier_idx: None,
            intercept: self.abstain_value,
            slope: 0.0,
            priority: 1,
        });
        lines.push(CandidateLine {
            regime: Regime::Trust,
            tier_idx: None,
            intercept: -self.loss,
            slope: self.upside + self.loss,
            priority: 0,
        });

        for (idx, tier) in self.tiers.iter().enumerate() {
            let alpha = tier.fp_rate;
            let beta = tier.fn_rate;
            let c = tier.cost;
            let h = self.upside;
            let l = self.loss;
            let o = self.abstain_value;

            // Strategy A: Trust on pass, Abstain on fail.
            lines.push(CandidateLine {
                regime: Regime::Verify,
                tier_idx: Some(idx),
                intercept: -c - beta * l + (1.0 - beta) * o,
                slope: (1.0 - alpha) * h + beta * l + (alpha + beta - 1.0) * o,
                priority: 2 + 2 * idx,
            });
            // Strategy B: Abstain on pass, Trust on fail (active only for inverted signals).
            lines.push(CandidateLine {
                regime: Regime::Verify,
                tier_idx: Some(idx),
                intercept: -c + beta * o - (1.0 - beta) * l,
                slope: (1.0 - alpha - beta) * o + alpha * h + (1.0 - beta) * l,
                priority: 3 + 2 * idx,
            });
        }

        // Sort by slope ascending; for nearly identical slopes, higher intercept first, then priority.
        lines.sort_by(|a, b| {
            if (a.slope - b.slope).abs() <= 1e-14 {
                b.intercept
                    .total_cmp(&a.intercept)
                    .then_with(|| a.priority.cmp(&b.priority))
            } else {
                a.slope.total_cmp(&b.slope)
            }
        });

        // Deduplicate nearly parallel lines, keeping the highest-intercept winner.
        let mut unique_lines: Vec<CandidateLine> = Vec::with_capacity(lines.len());
        for line in lines {
            if let Some(prev) = unique_lines.last() {
                if (line.slope - prev.slope).abs() <= 1e-14 {
                    continue;
                }
            }
            unique_lines.push(line);
        }

        // Upper envelope via monotone Convex Hull Trick.
        let mut hull: Vec<(CandidateLine, f64)> = Vec::with_capacity(unique_lines.len());
        for line in unique_lines {
            let mut left_x = f64::NEG_INFINITY;
            while let Some((top_line, top_left)) = hull.last() {
                let intersect =
                    (top_line.intercept - line.intercept) / (line.slope - top_line.slope);
                if intersect <= *top_left + 1e-14 {
                    hull.pop();
                } else {
                    left_x = intersect;
                    break;
                }
            }
            hull.push((line, left_x));
        }

        // Clip hull segments to [0.0, 1.0].
        let mut intervals: Vec<RegimeInterval> = Vec::new();
        for i in 0..hull.len() {
            let raw_low = hull[i].1;
            let raw_high = if i + 1 < hull.len() {
                hull[i + 1].1
            } else {
                f64::INFINITY
            };
            let low = raw_low.max(0.0);
            let high = raw_high.min(1.0);
            if high - low <= INTERVAL_EPS {
                continue;
            }
            let line = &hull[i].0;
            let tier_id = line.tier_idx.map(|idx| self.tiers[idx].id.clone());

            if let Some(prev) = intervals.last_mut() {
                if prev.regime == line.regime
                    && prev.tier_id == tier_id
                    && (prev.slope - line.slope).abs() <= 1e-12
                    && (prev.intercept - line.intercept).abs() <= 1e-12
                {
                    prev.p_high = high;
                    continue;
                }
            }

            intervals.push(RegimeInterval {
                p_low: low,
                p_high: high,
                regime: line.regime,
                tier_id,
                intercept: line.intercept,
                slope: line.slope,
            });
        }

        if let Some(first) = intervals.first_mut() {
            first.p_low = 0.0;
        }
        if let Some(last) = intervals.last_mut() {
            last.p_high = 1.0;
        }

        let breakpoints = intervals
            .iter()
            .skip(1)
            .map(|seg| seg.p_low)
            .collect::<Vec<_>>();

        PolicyFrontier {
            intervals,
            breakpoints,
            chow_threshold: self.chow_threshold(),
        }
    }

    /// Evaluate realized spend, exploit loss, and net utility against a `0.85` static cutoff and verify-all.
    pub fn evaluate_frontier(
        &self,
        posteriors: &[f64],
        outcomes: &[u8],
        seeds: &[u64],
    ) -> Result<FrontierReport, AssizeError> {
        self.evaluate_frontier_with_cutoff(posteriors, outcomes, seeds, 0.85)
    }

    /// Evaluate realized spend, exploit loss, and net utility with an explicit static cutoff.
    pub fn evaluate_frontier_with_cutoff(
        &self,
        posteriors: &[f64],
        outcomes: &[u8],
        seeds: &[u64],
        static_cutoff: f64,
    ) -> Result<FrontierReport, AssizeError> {
        if posteriors.len() != outcomes.len() || posteriors.len() != seeds.len() {
            return Err(AssizeError::LengthMismatch {
                posteriors: posteriors.len(),
                outcomes: outcomes.len(),
                seeds: seeds.len(),
            });
        }
        if !static_cutoff.is_finite() || !(0.0..=1.0).contains(&static_cutoff) {
            return Err(AssizeError::InvalidStaticCutoff(static_cutoff));
        }

        let mut verification_spend = 0.0;
        let mut exploit_loss = 0.0;
        let mut net_utility = 0.0;
        let mut audited_count = 0_usize;

        let mut static_exploit_loss = 0.0;
        let mut static_net_utility = 0.0;

        let mut verify_all_spend = 0.0;
        let mut verify_all_exploit_loss = 0.0;
        let mut verify_all_net_utility = 0.0;

        for idx in 0..posteriors.len() {
            let p = posteriors[idx];
            let y = outcomes[idx];
            if y > 1 {
                return Err(AssizeError::InvalidOutcome {
                    index: idx,
                    value: y,
                });
            }
            let seed = seeds[idx];
            let decision = self.decide(p, seed)?;
            let sig_u = uniform_unit_f64(seed ^ SIGNAL_STREAM_TAG);

            // 1. Assize policy realization.
            match decision.regime {
                Regime::Abstain => {
                    net_utility += self.abstain_value;
                }
                Regime::Trust => {
                    if y == 1 {
                        net_utility += self.upside;
                    } else {
                        net_utility -= self.loss;
                        exploit_loss += self.loss;
                    }
                }
                Regime::Verify => {
                    audited_count += 1;
                    let tier_id = decision.tier_id.as_deref().unwrap_or_default();
                    let tier = self
                        .tiers
                        .iter()
                        .find(|t| t.id == tier_id)
                        .expect("decision tier_id must exist");
                    verification_spend += tier.cost;
                    let eval = self.eval_tier(tier, p);
                    let passed = if y == 1 {
                        sig_u >= tier.fp_rate
                    } else {
                        sig_u < tier.fn_rate
                    };
                    let trust_after = if passed {
                        eval.trust_on_pass
                    } else {
                        eval.trust_on_fail
                    };
                    if trust_after {
                        if y == 1 {
                            net_utility += -tier.cost + self.upside;
                        } else {
                            net_utility += -tier.cost - self.loss;
                            exploit_loss += self.loss;
                        }
                    } else {
                        net_utility += -tier.cost + self.abstain_value;
                    }
                }
                Regime::SpotAudit => {
                    audited_count += 1;
                    let tier_id = decision.tier_id.as_deref().unwrap_or_default();
                    let tier = self
                        .tiers
                        .iter()
                        .find(|t| t.id == tier_id)
                        .expect("spot audit tier_id must exist");
                    verification_spend += tier.cost;
                    let passed = if y == 1 {
                        sig_u >= tier.fp_rate
                    } else {
                        sig_u < tier.fn_rate
                    };
                    if passed {
                        if y == 1 {
                            net_utility += -tier.cost + self.upside;
                        } else {
                            net_utility += -tier.cost - self.loss;
                            exploit_loss += self.loss;
                        }
                    } else {
                        net_utility += -tier.cost + self.abstain_value;
                    }
                }
            }

            // 2. Static posterior cutoff baseline.
            if p >= static_cutoff {
                if y == 1 {
                    static_net_utility += self.upside;
                } else {
                    static_net_utility -= self.loss;
                    static_exploit_loss += self.loss;
                }
            } else {
                static_net_utility += self.abstain_value;
            }

            // 3. Verify-all baseline (runs most thorough tier on every item).
            if let Some(top_idx) = self.most_thorough_tier_idx {
                let top_tier = &self.tiers[top_idx];
                verify_all_spend += top_tier.cost;
                let passed = if y == 1 {
                    sig_u >= top_tier.fp_rate
                } else {
                    sig_u < top_tier.fn_rate
                };
                if passed {
                    if y == 1 {
                        verify_all_net_utility += -top_tier.cost + self.upside;
                    } else {
                        verify_all_net_utility += -top_tier.cost - self.loss;
                        verify_all_exploit_loss += self.loss;
                    }
                } else {
                    verify_all_net_utility += -top_tier.cost + self.abstain_value;
                }
            } else if y == 1 {
                verify_all_net_utility += self.upside;
            } else {
                verify_all_net_utility -= self.loss;
                verify_all_exploit_loss += self.loss;
            }
        }

        let n = posteriors.len();
        let audit_rate = if n > 0 {
            (audited_count as f64) / (n as f64)
        } else {
            0.0
        };

        Ok(FrontierReport {
            n_decisions: n,
            verification_spend,
            exploit_loss,
            total_cost: verification_spend + exploit_loss,
            net_utility,
            audit_rate,
            static_exploit_loss,
            static_total_cost: static_exploit_loss,
            static_net_utility,
            verify_all_spend,
            verify_all_exploit_loss,
            verify_all_total_cost: verify_all_spend + verify_all_exploit_loss,
            verify_all_net_utility,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chow_threshold_and_noiseless_verification_region() {
        // H = 40, L = 60, O = 0 => Chow tau = 60 / 100 = 0.60.
        // Perfect verifier with c_V = 12:
        // Abstain vs Verify: p * 40 - 12 = 0 => p_low = 0.30.
        // Verify vs Trust: (1 - p) * 60 = 12 => p_high = 0.80.
        let tier = VerificationTier::new("exact", 12.0, 0.0, 0.0).unwrap();
        let policy = LadderPolicy::new(vec![tier], 40.0, 60.0, 0.0, 0.0, 0.0, 0.25).unwrap();
        let frontier = policy.thresholds();

        assert!((frontier.chow_threshold - 0.60).abs() < 1e-12);
        assert_eq!(frontier.intervals.len(), 3);
        assert_eq!(frontier.intervals[0].regime, Regime::Abstain);
        assert_eq!(frontier.intervals[1].regime, Regime::Verify);
        assert_eq!(frontier.intervals[2].regime, Regime::Trust);
        assert!((frontier.breakpoints[0] - 0.30).abs() < 1e-12);
        assert!((frontier.breakpoints[1] - 0.80).abs() < 1e-12);

        // When verifier cost exceeds H*L/(H+L) = 24, direct Chow cutoff at 0.60 is recovered.
        let pricey = VerificationTier::new("pricey", 30.0, 0.0, 0.0).unwrap();
        let unverified = LadderPolicy::new(vec![pricey], 40.0, 60.0, 0.0, 0.0, 0.0, 0.25).unwrap();
        let f2 = unverified.thresholds();
        assert_eq!(f2.intervals.len(), 2);
        assert!((f2.breakpoints[0] - 0.60).abs() < 1e-12);
        assert_eq!(unverified.decide(0.59, 1).unwrap().regime, Regime::Abstain);
        assert_eq!(unverified.decide(0.61, 1).unwrap().regime, Regime::Trust);
    }

    #[test]
    fn monotonicity_in_loss_and_tier_cost() {
        let t_cheap = VerificationTier::new("v1", 5.0, 0.05, 0.02).unwrap();
        let t_dear = VerificationTier::new("v1", 15.0, 0.05, 0.02).unwrap();

        let p_low_loss =
            LadderPolicy::new(vec![t_cheap.clone()], 50.0, 40.0, 0.0, 0.1, 0.0, 0.5).unwrap();
        let p_high_loss =
            LadderPolicy::new(vec![t_cheap], 50.0, 120.0, 0.0, 0.1, 0.0, 0.5).unwrap();
        let p_dear_cost = LadderPolicy::new(vec![t_dear], 50.0, 120.0, 0.0, 0.1, 0.0, 0.5).unwrap();

        // Higher loss pushes the upper trust threshold rightward and increases spot-audit rate.
        let trust_cut_low = *p_low_loss.thresholds().breakpoints.last().unwrap();
        let trust_cut_high = *p_high_loss.thresholds().breakpoints.last().unwrap();
        assert!(trust_cut_high > trust_cut_low);
        assert!(p_high_loss.spot_audit_probability(0.97) > p_low_loss.spot_audit_probability(0.97));

        // Higher verification cost shrinks the verification band and lowers expected value.
        let verify_width_cheap: f64 = p_high_loss
            .thresholds()
            .intervals
            .iter()
            .filter(|seg| seg.regime == Regime::Verify)
            .map(|seg| seg.p_high - seg.p_low)
            .sum();
        let verify_width_dear: f64 = p_dear_cost
            .thresholds()
            .intervals
            .iter()
            .filter(|seg| seg.regime == Regime::Verify)
            .map(|seg| seg.p_high - seg.p_low)
            .sum();
        assert!(verify_width_dear < verify_width_cheap);
        assert!(
            p_dear_cost.decide(0.75, 42).unwrap().expected_value
                <= p_high_loss.decide(0.75, 42).unwrap().expected_value
        );
    }

    #[test]
    fn spot_audit_empirical_convergence() {
        let t1 = VerificationTier::new("fast", 2.0, 0.10, 0.02).unwrap();
        let t2 = VerificationTier::new("deep", 20.0, 0.01, 0.01).unwrap();
        let policy = LadderPolicy::new(vec![t1, t2], 50.0, 200.0, 0.0, 0.15, 0.01, 0.40).unwrap();

        let p = 0.99;
        let expected_q = policy.spot_audit_probability(p);
        assert!(expected_q > 0.01 && expected_q < 0.40);

        let trials = 20_000_u64;
        let mut audits = 0_u64;
        for seed in 0..trials {
            let d = policy.decide(p, seed).unwrap();
            assert!((d.audit_probability - expected_q).abs() < 1e-12);
            if d.is_spot_audit {
                assert_eq!(d.regime, Regime::SpotAudit);
                assert_eq!(d.tier_id.as_deref(), Some("fast"));
                audits += 1;
            } else {
                assert_eq!(d.regime, Regime::Trust);
                assert_eq!(d.tier_id, None);
            }
        }
        let empirical = (audits as f64) / (trials as f64);
        assert!((empirical - expected_q).abs() < 0.01);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(VerificationTier::new("", 1.0, 0.0, 0.0).is_err());
        assert!(VerificationTier::new("t", 0.0, 0.0, 0.0).is_err());
        assert!(VerificationTier::new("t", f64::NAN, 0.0, 0.0).is_err());
        assert!(VerificationTier::new("t", 1.0, 1.0, 0.0).is_err());
        assert!(VerificationTier::new("t", 1.0, 0.0, -0.1).is_err());

        let t = VerificationTier::new("t", 1.0, 0.0, 0.0).unwrap();
        assert!(
            LadderPolicy::new(vec![t.clone(), t.clone()], 10.0, 10.0, 0.0, 0.0, 0.0, 0.2).is_err()
        );
        assert!(LadderPolicy::new(vec![t.clone()], 10.0, 10.0, 0.0, 1.0, 0.0, 0.2).is_err());
        assert!(LadderPolicy::new(vec![t.clone()], 10.0, 10.0, 0.0, 0.0, 0.5, 0.2).is_err());

        let policy = LadderPolicy::new(vec![t], 10.0, 10.0, 0.0, 0.0, 0.0, 0.2).unwrap();
        assert!(policy.decide(f64::NAN, 0).is_err());
        assert!(policy.decide(1.01, 0).is_err());
        assert!(policy.evaluate_frontier(&[0.5], &[2], &[0]).is_err());
    }
}
