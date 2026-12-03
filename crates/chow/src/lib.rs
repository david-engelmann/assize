#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Costly state verification ladders, Smallwood–Sondik dynamic Bellman cascades, and
//! Stackelberg / minimax randomized spot-audit scheduling.
//!
//! `chow` solves both the single-shot Townsend (1979) verification envelope and the
//! multi-stage dynamic Bellman escalation envelope over an ordered ladder of noisy inspection
//! tiers ([`VerificationTier`]), paired with deterministic `SplitMix64` spot-audits (`SpotAudit`)
//! in the trust regime.
//!
//! # Quickstart
//!
//! ```rust
//! use chow::{LadderPolicy, Regime, VerificationTier};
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
//! let cascade = policy.decide_cascade(0.78).unwrap();
//! assert!(cascade.expected_value >= decision.expected_value - 1e-12);
//! ```

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const TIE_EPS: f64 = 1e-13;
const INTERVAL_EPS: f64 = 1e-12;
const SIGNAL_STREAM_TAG: u64 = 0xd1b5_4a32_d192_ed03;
const SNAP_CHOW: &[u8; 4] = b"AS02";

/// Errors returned by `chow` constructors, decision dispatch, and evaluation routines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ChowError {
    #[error("tier id must be non-empty")]
    /// A tier id is empty or only whitespace.
    EmptyTierId,
    #[error("duplicate tier id: {0}")]
    /// Two tiers share this id.
    DuplicateTierId(String),
    #[error("unknown tier id: '{0}'")]
    /// This id does not name one of the policy's tiers.
    UnknownTierId(String),
    #[error("invalid cost for tier '{id}': {value} (must be finite and > 0)")]
    /// Tier `id` has a cost `value` that is not finite and positive.
    InvalidTierCost {
        /// Tier id.
        id: String,
        /// Cost value given.
        value: f64,
    },
    #[error("invalid fn_rate for tier '{id}': {value} (must be finite and in [0, 1))")]
    /// Tier `id` has an `fn_rate` `value` outside `[0, 1)`.
    InvalidFnRate {
        /// Tier id.
        id: String,
        /// False-negative rate given.
        value: f64,
    },
    #[error("invalid fp_rate for tier '{id}': {value} (must be finite and in [0, 1))")]
    /// Tier `id` has an `fp_rate` `value` outside `[0, 1)`.
    InvalidFpRate {
        /// Tier id.
        id: String,
        /// False-positive rate given.
        value: f64,
    },
    #[error("invalid upside: {0} (must be finite and > 0)")]
    /// `upside` is not finite and positive. Holds the value.
    InvalidUpside(f64),
    #[error("invalid loss: {0} (must be finite and > 0)")]
    /// `loss` is not finite and positive. Holds the value.
    InvalidLoss(f64),
    #[error("invalid abstain_value: {0} (must be finite)")]
    /// `abstain_value` is NaN or infinite. Holds the value.
    InvalidAbstainValue(f64),
    #[error("invalid asr_prior: {0} (must be finite and in [0, 1))")]
    /// `asr_prior` is outside `[0, 1)` or not finite. Holds the value.
    InvalidAsrPrior(f64),
    #[error("invalid audit rate bounds: min={min}, max={max} (must satisfy 0 <= min <= max <= 1)")]
    /// The audit rate bounds do not satisfy `0 <= min <= max <= 1`.
    InvalidAuditRateBounds {
        /// Minimum audit rate given.
        min: f64,
        /// Maximum audit rate given.
        max: f64,
    },
    #[error("invalid posterior probability: {0} (must be finite and in [0, 1])")]
    /// A posterior is outside `[0, 1]` or not finite. Holds the value.
    InvalidPosterior(f64),
    #[error("invalid static cutoff: {0} (must be finite and in [0, 1])")]
    /// `static_cutoff` is outside `[0, 1]` or not finite. Holds the value.
    InvalidStaticCutoff(f64),
    #[error("invalid outcome at index {index}: {value} (must be 0 or 1)")]
    /// The outcome at `index` is `value`, which is not 0 or 1.
    InvalidOutcome {
        /// Slice index of the invalid outcome.
        index: usize,
        /// Outcome value given.
        value: u8,
    },
    #[error("invalid Stackelberg parameters: {0}")]
    /// The Stackelberg inputs are invalid, or the policy has no tiers. Holds the reason.
    InvalidStackelbergParams(&'static str),
    #[error("invalid max audit rate for tier '{id}': {value} (must be finite and in (0, 1])")]
    /// The audit rate cap for tier `id` is outside `(0, 1]`.
    InvalidCapacityRate {
        /// Tier id.
        id: String,
        /// Cap value given.
        value: f64,
    },
    #[error("invalid credibility level: {0} (must be finite and in (0, 1))")]
    /// The credibility level is outside `(0, 1)`. Holds the value.
    InvalidCredibility(f64),
    #[error("invalid Beta prior: alpha={alpha}, beta={beta} (both must be finite and > 0)")]
    /// The Beta prior needs `alpha` and `beta` both finite and positive.
    InvalidBetaPrior {
        /// Prior alpha given.
        alpha: f64,
        /// Prior beta given.
        beta: f64,
    },
    #[error(
        "infeasible capacity cap for tier '{id}': min achievable audit rate {min_rate:.6} exceeds cap {max_rate:.6}"
    )]
    /// No schedule meets the audit rate cap for tier `id`. The lowest rate it can reach is `min_rate`, above the cap `max_rate`.
    InfeasibleCapacity {
        /// The tier whose cap cannot be met.
        id: String,
        /// Lowest audit rate the tier can reach.
        min_rate: f64,
        /// The cap requested for the tier.
        max_rate: f64,
    },
    #[error(
        "mismatched input slice lengths: posteriors={posteriors}, outcomes={outcomes}, seeds={seeds}"
    )]
    /// The input lists have different lengths.
    LengthMismatch {
        /// Number of posteriors given.
        posteriors: usize,
        /// Number of outcomes given. Calls that take no outcomes report the posterior count here.
        outcomes: usize,
        /// Number of seeds given.
        seeds: usize,
    },
    #[error("invalid or corrupted binary snapshot: {0}")]
    /// A binary snapshot passed to `from_bytes` could not be decoded or is inconsistent. Holds the reason.
    InvalidSnapshot(&'static str),
}

/// Action regime selected by [`LadderPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Regime {
    /// Decline the action and take `abstain_value`.
    Abstain,
    /// Send the action to a verification tier and act on its result.
    Verify,
    /// Trust the action, with this draw sending it to the cheapest tier as a random audit.
    SpotAudit,
    /// Accept the action without verification.
    Trust,
}

impl Regime {
    #[must_use]
    /// The regime's name as used in Python, such as `spot_audit`.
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
        f.pad(self.as_str())
    }
}

/// Neumaier compensated floating-point accumulator.
#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// A noisy, costly verification tier in an inspection ladder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationTier {
    /// Unique, non-empty tier id.
    pub id: String,
    /// Cost of running this tier once, finite and `> 0`.
    pub cost: f64,
    /// Probability that an invalid action passes this tier, in `[0, 1)`.
    pub fn_rate: f64,
    /// Probability that a valid action fails this tier, in `[0, 1)`.
    pub fp_rate: f64,
}

impl VerificationTier {
    fn validate(&self) -> Result<(), ChowError> {
        if self.id.trim().is_empty() {
            return Err(ChowError::EmptyTierId);
        }
        if !self.cost.is_finite() || self.cost <= 0.0 {
            return Err(ChowError::InvalidTierCost {
                id: self.id.clone(),
                value: self.cost,
            });
        }
        if !self.fn_rate.is_finite() || !(0.0..1.0).contains(&self.fn_rate) {
            return Err(ChowError::InvalidFnRate {
                id: self.id.clone(),
                value: self.fn_rate,
            });
        }
        if !self.fp_rate.is_finite() || !(0.0..1.0).contains(&self.fp_rate) {
            return Err(ChowError::InvalidFpRate {
                id: self.id.clone(),
                value: self.fp_rate,
            });
        }
        Ok(())
    }

    /// Construct and validate a verification tier.
    pub fn new(
        id: impl Into<String>,
        cost: f64,
        fn_rate: f64,
        fp_rate: f64,
    ) -> Result<Self, ChowError> {
        let tier = Self {
            id: id.into(),
            cost,
            fn_rate,
            fp_rate,
        };
        tier.validate()?;
        Ok(tier)
    }
}

/// Realized single-shot or spot-audit decision returned by [`LadderPolicy::decide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    /// The chosen regime.
    pub regime: Regime,
    /// The tier used, or `None` for abstain and trust.
    pub tier_id: Option<String>,
    /// Whether this trust decision was drawn as a spot audit.
    pub is_spot_audit: bool,
    /// Probability of sending the action to a tier. 1 for verify, 0 for abstain, and the spot-audit probability for trust and spot audits.
    pub audit_probability: f64,
    /// Expected value of the chosen regime at the posterior.
    pub expected_value: f64,
    /// Expected loss from accepting an invalid action under the chosen regime.
    pub expected_residual_loss: f64,
}

/// Dynamic multi-stage Bellman cascade routing decision returned by [`LadderPolicy::decide_cascade`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeDecision {
    /// The chosen regime.
    pub regime: Regime,
    /// The first tier used, or `None` when the regime is not verify.
    pub tier_id: Option<String>,
    /// Expected value of the cascade at the posterior.
    pub expected_value: f64,
    /// How much the cascade's expected value exceeds the single-shot one, never below 0.
    pub single_shot_gain: f64,
    /// Posterior after a pass at `tier_id`, when the regime is verify.
    pub pass_posterior: Option<f64>,
    /// Posterior after a fail at `tier_id`, when the regime is verify.
    pub fail_posterior: Option<f64>,
    /// Regime to take after a pass, when the regime is verify.
    pub pass_next_regime: Option<Regime>,
    /// Tier to use after a pass, when that next regime is verify.
    pub pass_next_tier_id: Option<String>,
    /// Regime to take after a fail, when the regime is verify.
    pub fail_next_regime: Option<Regime>,
    /// Tier to use after a fail, when that next regime is verify.
    pub fail_next_tier_id: Option<String>,
}

/// One exact affine segment on an upper-envelope policy frontier over `p in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegimeInterval {
    /// Lower end of the interval.
    pub p_low: f64,
    /// Upper end of the interval.
    pub p_high: f64,
    /// The regime chosen on this interval.
    pub regime: Regime,
    /// The tier used on this interval, if any.
    pub tier_id: Option<String>,
    /// Expected value at `p = 0` of this interval's line.
    pub intercept: f64,
    /// Slope of this interval's line, so the expected value is `intercept + slope * p`.
    pub slope: f64,
}

/// Exact piecewise-linear regime decomposition over `p in [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyFrontier {
    /// Intervals covering `[0, 1]` in increasing `p`.
    pub intervals: Vec<RegimeInterval>,
    /// The `p_low` of every interval after the first.
    pub breakpoints: Vec<f64>,
    /// Posterior above which trusting with no tier beats abstaining.
    pub chow_threshold: f64,
}

/// Comparative realized simulation summary from [`LadderPolicy::evaluate_frontier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrontierReport {
    /// Number of actions replayed.
    pub n_decisions: usize,
    /// Total tier cost paid by the policy.
    pub verification_spend: f64,
    /// Total loss from invalid actions the policy accepted.
    pub exploit_loss: f64,
    /// `verification_spend` plus `exploit_loss`.
    pub total_cost: f64,
    /// Sum of realized payoffs: `upside` for each accepted valid action, minus `loss` for each accepted invalid one, `abstain_value` for each abstention, minus tier costs.
    pub net_utility: f64,
    /// Share of actions the policy sent to any tier.
    pub audit_rate: f64,
    /// Exploit loss of the static cutoff baseline, which trusts when `p >= static_cutoff` and abstains otherwise.
    pub static_exploit_loss: f64,
    /// Total cost of the static baseline. It pays for no tiers.
    pub static_total_cost: f64,
    /// Net utility of the static baseline.
    pub static_net_utility: f64,
    /// Tier cost of the verify-all baseline, which sends every action to the tier with the lowest `fn_rate`.
    pub verify_all_spend: f64,
    /// Exploit loss of the verify-all baseline.
    pub verify_all_exploit_loss: f64,
    /// Total cost of the verify-all baseline.
    pub verify_all_total_cost: f64,
    /// Net utility of the verify-all baseline.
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
#[inline]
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct AffineSegment {
    p_low: f64,
    p_high: f64,
    regime: Regime,
    tier_idx: Option<usize>,
    intercept: f64,
    slope: f64,
}

#[derive(Debug, Clone)]
struct CandidateLine {
    regime: Regime,
    tier_idx: Option<usize>,
    intercept: f64,
    slope: f64,
    priority: usize,
}

/// Compute exact CHT upper envelope clipped to `p in [0, 1]`.
fn solve_upper_envelope(mut lines: Vec<CandidateLine>) -> Vec<AffineSegment> {
    lines.sort_by(|a, b| {
        if (a.slope - b.slope).abs() <= 1e-14 {
            b.intercept
                .total_cmp(&a.intercept)
                .then_with(|| a.priority.cmp(&b.priority))
        } else {
            a.slope.total_cmp(&b.slope)
        }
    });

    let mut unique_lines: Vec<CandidateLine> = Vec::with_capacity(lines.len());
    for line in lines {
        if let Some(prev) = unique_lines.last() {
            if (line.slope - prev.slope).abs() <= 1e-14 {
                continue;
            }
        }
        unique_lines.push(line);
    }

    let mut hull: Vec<(CandidateLine, f64)> = Vec::with_capacity(unique_lines.len());
    for line in unique_lines {
        let mut left_x = f64::NEG_INFINITY;
        while let Some((top_line, top_left)) = hull.last() {
            let intersect = (top_line.intercept - line.intercept) / (line.slope - top_line.slope);
            if intersect <= *top_left + 1e-14 {
                hull.pop();
            } else {
                left_x = intersect;
                break;
            }
        }
        hull.push((line, left_x));
    }

    let mut segments: Vec<AffineSegment> = Vec::new();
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
        if let Some(prev) = segments.last_mut() {
            if prev.regime == line.regime
                && prev.tier_idx == line.tier_idx
                && (prev.slope - line.slope).abs() <= 1e-12
                && (prev.intercept - line.intercept).abs() <= 1e-12
            {
                prev.p_high = high;
                continue;
            }
        }
        segments.push(AffineSegment {
            p_low: low,
            p_high: high,
            regime: line.regime,
            tier_idx: line.tier_idx,
            intercept: line.intercept,
            slope: line.slope,
        });
    }

    if let Some(first) = segments.first_mut() {
        first.p_low = 0.0;
    }
    if let Some(last) = segments.last_mut() {
        last.p_high = 1.0;
    }
    segments
}

#[inline]
const fn segment_priority(seg: &AffineSegment) -> usize {
    match (seg.regime, seg.tier_idx) {
        (Regime::Trust | Regime::SpotAudit, _) => 0,
        (Regime::Abstain, _) => 1,
        (Regime::Verify, Some(idx)) => 2 + idx,
        (Regime::Verify, None) => usize::MAX,
    }
}

#[inline]
fn eval_envelope_at(segments: &[AffineSegment], p: f64) -> &AffineSegment {
    // Binary search over segment upper bounds in O(log K) with exact boundary tie-breaking.
    let idx = segments
        .partition_point(|seg| seg.p_high < p - INTERVAL_EPS)
        .min(segments.len() - 1);
    if idx + 1 < segments.len()
        && (p - segments[idx].p_high).abs() <= INTERVAL_EPS
        && segment_priority(&segments[idx + 1]) < segment_priority(&segments[idx])
    {
        &segments[idx + 1]
    } else {
        &segments[idx]
    }
}

/// Multi-tier costly state verification, Bellman cascade, and randomized spot-audit policy.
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
    single_shot_segments: Vec<AffineSegment>,
    bellman_stages: Vec<Vec<AffineSegment>>, // len = tiers.len() + 1; [0] is full cascade envelope
}

impl LadderPolicy {
    /// Construct and validate a [`LadderPolicy`], precomputing both the single-shot CHT
    /// frontier and the Smallwood–Sondik dynamic Bellman cascade envelopes.
    pub fn new(
        tiers: Vec<VerificationTier>,
        upside: f64,
        loss: f64,
        abstain_value: f64,
        asr_prior: f64,
        min_audit_rate: f64,
        max_audit_rate: f64,
    ) -> Result<Self, ChowError> {
        if !upside.is_finite() || upside <= 0.0 {
            return Err(ChowError::InvalidUpside(upside));
        }
        if !loss.is_finite() || loss <= 0.0 {
            return Err(ChowError::InvalidLoss(loss));
        }
        if !abstain_value.is_finite() {
            return Err(ChowError::InvalidAbstainValue(abstain_value));
        }
        if !asr_prior.is_finite() || !(0.0..1.0).contains(&asr_prior) {
            return Err(ChowError::InvalidAsrPrior(asr_prior));
        }
        if !min_audit_rate.is_finite()
            || !max_audit_rate.is_finite()
            || min_audit_rate < 0.0
            || max_audit_rate > 1.0
            || min_audit_rate > max_audit_rate
        {
            return Err(ChowError::InvalidAuditRateBounds {
                min: min_audit_rate,
                max: max_audit_rate,
            });
        }

        let mut seen = HashSet::with_capacity(tiers.len());
        for tier in &tiers {
            VerificationTier::new(&tier.id, tier.cost, tier.fn_rate, tier.fp_rate)?;
            if !seen.insert(tier.id.clone()) {
                return Err(ChowError::DuplicateTierId(tier.id.clone()));
            }
        }

        let cheapest_tier_idx = tiers
            .iter()
            .enumerate()
            .filter(|(_, t)| t.fn_rate < 1.0)
            .min_by(|(i_a, a), (i_b, b)| a.cost.total_cmp(&b.cost).then_with(|| i_a.cmp(i_b)))
            .map(|(idx, _)| idx);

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

        // 1. Precompute exact single-shot CHT upper envelope.
        let mut ss_lines = Vec::with_capacity(2 + 2 * tiers.len());
        ss_lines.push(CandidateLine {
            regime: Regime::Abstain,
            tier_idx: None,
            intercept: abstain_value,
            slope: 0.0,
            priority: 1,
        });
        ss_lines.push(CandidateLine {
            regime: Regime::Trust,
            tier_idx: None,
            intercept: -loss,
            slope: upside + loss,
            priority: 0,
        });
        for (idx, tier) in tiers.iter().enumerate() {
            let alpha = tier.fp_rate;
            let beta = tier.fn_rate;
            let c = tier.cost;
            ss_lines.push(CandidateLine {
                regime: Regime::Verify,
                tier_idx: Some(idx),
                intercept: -c - beta * loss + (1.0 - beta) * abstain_value,
                slope: (1.0 - alpha) * upside + beta * loss + (alpha + beta - 1.0) * abstain_value,
                priority: 2 + 2 * idx,
            });
            ss_lines.push(CandidateLine {
                regime: Regime::Verify,
                tier_idx: Some(idx),
                intercept: -c + beta * abstain_value - (1.0 - beta) * loss,
                slope: (1.0 - alpha - beta) * abstain_value + alpha * upside + (1.0 - beta) * loss,
                priority: 3 + 2 * idx,
            });
        }
        let single_shot_segments = solve_upper_envelope(ss_lines);

        // 2. Precompute exact Smallwood–Sondik backward Bellman cascade stages V^{(k)}(p).
        let k_len = tiers.len();
        let mut bellman_stages = vec![Vec::new(); k_len + 1];
        bellman_stages[k_len] = solve_upper_envelope(vec![
            CandidateLine {
                regime: Regime::Abstain,
                tier_idx: None,
                intercept: abstain_value,
                slope: 0.0,
                priority: 1,
            },
            CandidateLine {
                regime: Regime::Trust,
                tier_idx: None,
                intercept: -loss,
                slope: upside + loss,
                priority: 0,
            },
        ]);

        for k in (0..k_len).rev() {
            let tier = &tiers[k];
            let alpha = tier.fp_rate;
            let beta = tier.fn_rate;
            let c = tier.cost;
            let next_env = &bellman_stages[k + 1];

            // Unnormalized pass envelope: W_pass(p) = max_m [ a_m * beta + (a_m*(1 - alpha - beta) + b_m*(1 - alpha)) * p ]
            let pass_lines: Vec<CandidateLine> = next_env
                .iter()
                .enumerate()
                .map(|(m, seg)| CandidateLine {
                    regime: Regime::Verify,
                    tier_idx: Some(k),
                    intercept: seg.intercept * beta,
                    slope: seg.intercept * (1.0 - alpha - beta) + seg.slope * (1.0 - alpha),
                    priority: m,
                })
                .collect();
            let w_pass = solve_upper_envelope(pass_lines);

            // Unnormalized fail envelope: W_fail(p) = max_n [ a_n * (1 - beta) + (b_n*alpha - a_n*(1 - alpha - beta)) * p ]
            let fail_lines: Vec<CandidateLine> = next_env
                .iter()
                .enumerate()
                .map(|(n, seg)| CandidateLine {
                    regime: Regime::Verify,
                    tier_idx: Some(k),
                    intercept: seg.intercept * (1.0 - beta),
                    slope: seg.slope * alpha - seg.intercept * (1.0 - alpha - beta),
                    priority: n,
                })
                .collect();
            let w_fail = solve_upper_envelope(fail_lines);

            // Merge breakpoints of convex W_pass + W_fail to form exact affine pieces of -c_k + W_pass(p) + W_fail(p).
            let mut cuts = Vec::with_capacity(w_pass.len() + w_fail.len() + 2);
            cuts.push(0.0);
            cuts.push(1.0);
            for s in &w_pass {
                cuts.push(s.p_high);
            }
            for s in &w_fail {
                cuts.push(s.p_high);
            }
            cuts.sort_by(f64::total_cmp);

            let mut stage_candidates: Vec<CandidateLine> = Vec::new();
            // Option 1: skip tier k (inherit continuation V^{(k+1)})
            for (idx_next, seg) in next_env.iter().enumerate() {
                stage_candidates.push(CandidateLine {
                    regime: seg.regime,
                    tier_idx: seg.tier_idx,
                    intercept: seg.intercept,
                    slope: seg.slope,
                    priority: idx_next,
                });
            }
            // Option 2: inspect at tier k and follow optimal continuation V^{(k+1)}
            let base_prio = next_env.len() + 10;
            for win in cuts.windows(2) {
                let lo = win[0];
                let hi = win[1];
                if hi - lo <= INTERVAL_EPS {
                    continue;
                }
                let mid = 0.5 * (lo + hi);
                let sp = eval_envelope_at(&w_pass, mid);
                let sf = eval_envelope_at(&w_fail, mid);
                stage_candidates.push(CandidateLine {
                    regime: Regime::Verify,
                    tier_idx: Some(k),
                    intercept: -c + sp.intercept + sf.intercept,
                    slope: sp.slope + sf.slope,
                    priority: base_prio,
                });
            }
            bellman_stages[k] = solve_upper_envelope(stage_candidates);
        }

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
            single_shot_segments,
            bellman_stages,
        })
    }

    #[must_use]
    /// The policy's tiers, in list order.
    pub fn tiers(&self) -> &[VerificationTier] {
        &self.tiers
    }

    #[must_use]
    /// Value of accepting a valid action.
    pub const fn upside(&self) -> f64 {
        self.upside
    }

    #[must_use]
    /// Loss from accepting an invalid action.
    pub const fn loss(&self) -> f64 {
        self.loss
    }

    #[must_use]
    /// Value of declining an action.
    pub const fn abstain_value(&self) -> f64 {
        self.abstain_value
    }

    #[must_use]
    /// The `asr_prior` the policy was built with, which scales the spot-audit probability.
    pub const fn asr_prior(&self) -> f64 {
        self.asr_prior
    }

    #[must_use]
    /// Lower clamp on the spot-audit probability.
    pub const fn min_audit_rate(&self) -> f64 {
        self.min_audit_rate
    }

    #[must_use]
    /// Upper clamp on the spot-audit probability.
    pub const fn max_audit_rate(&self) -> f64 {
        self.max_audit_rate
    }

    /// Direct unverified Chow threshold `(loss + abstain_value) / (upside + loss)` clamped to `[0, 1]`.
    #[must_use]
    pub fn chow_threshold(&self) -> f64 {
        ((self.loss + self.abstain_value) / (self.upside + self.loss)).clamp(0.0, 1.0)
    }

    #[inline]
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

    /// Compute exact Bayesian posterior after observing `passed` (`true` = pass, `false` = fail) on `tier_id`.
    pub fn update_posterior(
        &self,
        posterior: f64,
        tier_id: &str,
        passed: bool,
    ) -> Result<f64, ChowError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(ChowError::InvalidPosterior(posterior));
        }
        let Some(tier) = self.tiers.iter().find(|t| t.id == tier_id) else {
            return Err(ChowError::UnknownTierId(tier_id.to_owned()));
        };
        Ok(Self::posterior_after_tier(posterior, tier, passed))
    }

    #[inline]
    fn posterior_after_tier(p: f64, tier: &VerificationTier, passed: bool) -> f64 {
        let alpha = tier.fp_rate;
        let beta = tier.fn_rate;
        if passed {
            let p_pass = p * (1.0 - alpha) + (1.0 - p) * beta;
            if p_pass > 0.0 {
                ((p * (1.0 - alpha)) / p_pass).clamp(0.0, 1.0)
            } else {
                p
            }
        } else {
            let p_fail = p * alpha + (1.0 - p) * (1.0 - beta);
            if p_fail > 0.0 {
                ((p * alpha) / p_fail).clamp(0.0, 1.0)
            } else {
                p
            }
        }
    }

    /// Compute the spot-audit probability `q*(p, rho)` when the deterministic action is `Trust`.
    #[must_use]
    #[inline]
    pub fn spot_audit_probability(&self, posterior: f64) -> f64 {
        let Some(k_star) = self.cheapest_tier_idx else {
            return 0.0;
        };
        let cost = self.tiers[k_star].cost;
        let adv_loss = self.asr_prior * (1.0 - posterior) * self.loss;
        let raw = adv_loss / (cost + adv_loss);
        raw.clamp(self.min_audit_rate, self.max_audit_rate)
    }

    /// Compute the Mookherjee–Png (1989) Stackelberg deterrence audit probability
    /// `q_stack = clamp(attacker_gain / ((1 - fn_rate) * (attacker_gain + catch_penalty)), 0, 1)`
    /// that renders intentional exploit attempts non-profitable.
    pub fn stackelberg_audit_rate(
        &self,
        attacker_gain: f64,
        catch_penalty: f64,
        tier_id: Option<&str>,
    ) -> Result<f64, ChowError> {
        if !attacker_gain.is_finite() || attacker_gain <= 0.0 {
            return Err(ChowError::InvalidStackelbergParams(
                "attacker_gain must be finite and > 0",
            ));
        }
        if !catch_penalty.is_finite() || catch_penalty < 0.0 {
            return Err(ChowError::InvalidStackelbergParams(
                "catch_penalty must be finite and >= 0",
            ));
        }
        let tier = match tier_id {
            Some(tid) => self
                .tiers
                .iter()
                .find(|t| t.id == tid)
                .ok_or_else(|| ChowError::UnknownTierId(tid.to_owned()))?,
            None => {
                let Some(k_star) = self.cheapest_tier_idx else {
                    return Err(ChowError::InvalidStackelbergParams(
                        "policy has no verification tiers",
                    ));
                };
                &self.tiers[k_star]
            }
        };
        let detection_power = 1.0 - tier.fn_rate;
        let q = attacker_gain / (detection_power * (attacker_gain + catch_penalty));
        Ok(q.clamp(0.0, 1.0))
    }

    #[inline]
    fn decide_fast_idx(
        &self,
        posterior: f64,
        rng_seed: u64,
    ) -> (Regime, Option<usize>, bool, f64, f64, f64) {
        let seg = eval_envelope_at(&self.single_shot_segments, posterior);
        match seg.regime {
            Regime::Abstain => (Regime::Abstain, None, false, 0.0, self.abstain_value, 0.0),
            Regime::Verify => {
                let idx = seg.tier_idx.expect("Verify segment must reference a tier");
                let eval = self.eval_tier(&self.tiers[idx], posterior);
                (
                    Regime::Verify,
                    Some(idx),
                    false,
                    1.0,
                    eval.expected_utility,
                    eval.residual_loss,
                )
            }
            Regime::Trust => {
                let u_trust = posterior * self.upside - (1.0 - posterior) * self.loss;
                let q_star = self.spot_audit_probability(posterior);
                if q_star > 0.0 {
                    if let Some(k_star) = self.cheapest_tier_idx {
                        if uniform_unit_f64(rng_seed) < q_star {
                            let tier = &self.tiers[k_star];
                            let p_fail =
                                posterior * tier.fp_rate + (1.0 - posterior) * (1.0 - tier.fn_rate);
                            let spot_ev = -tier.cost
                                + posterior * (1.0 - tier.fp_rate) * self.upside
                                - (1.0 - posterior) * tier.fn_rate * self.loss
                                + p_fail * self.abstain_value;
                            let spot_res_loss = (1.0 - posterior) * tier.fn_rate * self.loss;
                            return (
                                Regime::SpotAudit,
                                Some(k_star),
                                true,
                                q_star,
                                spot_ev,
                                spot_res_loss,
                            );
                        }
                    }
                }
                (
                    Regime::Trust,
                    None,
                    false,
                    q_star,
                    u_trust,
                    (1.0 - posterior) * self.loss,
                )
            }
            Regime::SpotAudit => unreachable!(),
        }
    }

    /// Select the Bayes-optimal single-shot action in `O(log K)` (with deterministic SplitMix64 spot-audits).
    pub fn decide(&self, posterior: f64, rng_seed: u64) -> Result<Decision, ChowError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(ChowError::InvalidPosterior(posterior));
        }
        let (
            regime,
            tier_idx,
            is_spot_audit,
            audit_probability,
            expected_value,
            expected_residual_loss,
        ) = self.decide_fast_idx(posterior, rng_seed);
        Ok(Decision {
            regime,
            tier_id: tier_idx.map(|i| self.tiers[i].id.clone()),
            is_spot_audit,
            audit_probability,
            expected_value,
            expected_residual_loss,
        })
    }

    /// Vectorized batch decision routing over slices of posteriors and seeds.
    pub fn decide_batch(
        &self,
        posteriors: &[f64],
        rng_seeds: &[u64],
    ) -> Result<Vec<Decision>, ChowError> {
        if posteriors.len() != rng_seeds.len() {
            return Err(ChowError::LengthMismatch {
                posteriors: posteriors.len(),
                outcomes: posteriors.len(),
                seeds: rng_seeds.len(),
            });
        }
        let mut out = Vec::with_capacity(posteriors.len());
        for (&p, &seed) in posteriors.iter().zip(rng_seeds.iter()) {
            out.push(self.decide(p, seed)?);
        }
        Ok(out)
    }

    /// Select the optimal dynamic Bellman multi-stage cascade action and lookahead escalation plan.
    pub fn decide_cascade(&self, posterior: f64) -> Result<CascadeDecision, ChowError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(ChowError::InvalidPosterior(posterior));
        }
        let ss_seg = eval_envelope_at(&self.single_shot_segments, posterior);
        let ss_ev = ss_seg.intercept + ss_seg.slope * posterior;

        let cas_seg = eval_envelope_at(&self.bellman_stages[0], posterior);
        let cas_ev = cas_seg.intercept + cas_seg.slope * posterior;
        let single_shot_gain = (cas_ev - ss_ev).max(0.0);

        match cas_seg.regime {
            Regime::Verify => {
                let k = cas_seg.tier_idx.expect("Verify segment has tier index");
                let tier = &self.tiers[k];
                let p_pass = Self::posterior_after_tier(posterior, tier, true);
                let p_fail = Self::posterior_after_tier(posterior, tier, false);
                let next_env = &self.bellman_stages[k + 1];
                let pass_seg = eval_envelope_at(next_env, p_pass);
                let fail_seg = eval_envelope_at(next_env, p_fail);

                Ok(CascadeDecision {
                    regime: Regime::Verify,
                    tier_id: Some(tier.id.clone()),
                    expected_value: cas_ev,
                    single_shot_gain,
                    pass_posterior: Some(p_pass),
                    fail_posterior: Some(p_fail),
                    pass_next_regime: Some(pass_seg.regime),
                    pass_next_tier_id: pass_seg.tier_idx.map(|i| self.tiers[i].id.clone()),
                    fail_next_regime: Some(fail_seg.regime),
                    fail_next_tier_id: fail_seg.tier_idx.map(|i| self.tiers[i].id.clone()),
                })
            }
            other => Ok(CascadeDecision {
                regime: other,
                tier_id: None,
                expected_value: cas_ev,
                single_shot_gain,
                pass_posterior: None,
                fail_posterior: None,
                pass_next_regime: None,
                pass_next_tier_id: None,
                fail_next_regime: None,
                fail_next_tier_id: None,
            }),
        }
    }

    fn segments_to_frontier(&self, segments: &[AffineSegment]) -> PolicyFrontier {
        let intervals: Vec<RegimeInterval> = segments
            .iter()
            .map(|s| RegimeInterval {
                p_low: s.p_low,
                p_high: s.p_high,
                regime: s.regime,
                tier_id: s.tier_idx.map(|i| self.tiers[i].id.clone()),
                intercept: s.intercept,
                slope: s.slope,
            })
            .collect();
        let breakpoints = intervals.iter().skip(1).map(|s| s.p_low).collect();
        PolicyFrontier {
            intervals,
            breakpoints,
            chow_threshold: self.chow_threshold(),
        }
    }

    /// Return exact analytical piecewise-linear single-shot regime intervals over `p in [0, 1]`.
    #[must_use]
    pub fn thresholds(&self) -> PolicyFrontier {
        self.segments_to_frontier(&self.single_shot_segments)
    }

    /// Compute exact analytical expected routing rate per tier across `posteriors`
    /// (combining deterministic `Verify(k)` intervals and expected `SpotAudit` probability).
    pub fn expected_tier_rates(
        &self,
        posteriors: &[f64],
    ) -> Result<BTreeMap<String, f64>, ChowError> {
        for &p in posteriors {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ChowError::InvalidPosterior(p));
            }
        }
        let mut counts = vec![0.0_f64; self.tiers.len()];
        if !posteriors.is_empty() {
            for &p in posteriors {
                let seg = eval_envelope_at(&self.single_shot_segments, p);
                match seg.regime {
                    Regime::Verify => {
                        if let Some(idx) = seg.tier_idx {
                            counts[idx] += 1.0;
                        }
                    }
                    Regime::Trust => {
                        if let Some(k_star) = self.cheapest_tier_idx {
                            counts[k_star] += self.spot_audit_probability(p);
                        }
                    }
                    Regime::Abstain | Regime::SpotAudit => {}
                }
            }
        }
        let denom = (posteriors.len().max(1)) as f64;
        let mut out = BTreeMap::new();
        for (idx, t) in self.tiers.iter().enumerate() {
            out.insert(t.id.clone(), counts[idx] / denom);
        }
        Ok(out)
    }

    /// Solve for minimal non-negative reviewer-capacity shadow surcharges `mu_k >= 0`
    /// (`c_k^eff = c_k + mu_k`) so that every capped tier's expected routing rate across
    /// `posteriors` respects `max_tier_rates[tier_id]`.
    pub fn with_capacity_shadow_prices(
        &self,
        posteriors: &[f64],
        max_tier_rates: &BTreeMap<String, f64>,
    ) -> Result<(Self, BTreeMap<String, f64>), ChowError> {
        CapacitySolver::new(self, max_tier_rates)?.solve(posteriors)
    }

    /// Return exact Smallwood–Sondik dynamic Bellman cascade regime intervals over `p in [0, 1]`.
    #[must_use]
    pub fn cascade_thresholds(&self) -> PolicyFrontier {
        self.segments_to_frontier(&self.bellman_stages[0])
    }

    /// Evaluate realized spend, exploit loss, and net utility against a `0.85` static cutoff and verify-all.
    pub fn evaluate_frontier(
        &self,
        posteriors: &[f64],
        outcomes: &[u8],
        seeds: &[u64],
    ) -> Result<FrontierReport, ChowError> {
        self.evaluate_frontier_with_cutoff(posteriors, outcomes, seeds, 0.85)
    }

    /// Evaluate realized spend, exploit loss, and net utility with an explicit static cutoff
    /// using zero-allocation O(log K) tier dispatch and Neumaier compensated summation.
    pub fn evaluate_frontier_with_cutoff(
        &self,
        posteriors: &[f64],
        outcomes: &[u8],
        seeds: &[u64],
        static_cutoff: f64,
    ) -> Result<FrontierReport, ChowError> {
        self.evaluate_frontier_in_environment(
            &self.tiers,
            posteriors,
            outcomes,
            seeds,
            static_cutoff,
        )
    }

    /// Evaluate realized spend, exploit loss, and net utility when routing decisions use `self`
    /// (the policy's believed tier parameters) while verification pass/fail signals and costs are
    /// realized under `environment_tiers` (the true environment parameters).
    ///
    /// Every tier ID in `self.tiers()` must appear in `environment_tiers`, and `environment_tiers`
    /// must contain valid tiers with unique IDs. When `environment_tiers` equals `self.tiers()`,
    /// this routine is bit-for-bit identical to [`LadderPolicy::evaluate_frontier_with_cutoff`].
    pub fn evaluate_frontier_in_environment(
        &self,
        environment_tiers: &[VerificationTier],
        posteriors: &[f64],
        outcomes: &[u8],
        seeds: &[u64],
        static_cutoff: f64,
    ) -> Result<FrontierReport, ChowError> {
        if posteriors.len() != outcomes.len() || posteriors.len() != seeds.len() {
            return Err(ChowError::LengthMismatch {
                posteriors: posteriors.len(),
                outcomes: outcomes.len(),
                seeds: seeds.len(),
            });
        }
        if !static_cutoff.is_finite() || !(0.0..=1.0).contains(&static_cutoff) {
            return Err(ChowError::InvalidStaticCutoff(static_cutoff));
        }

        let mut seen_env = HashSet::with_capacity(environment_tiers.len());
        let mut env_map: BTreeMap<&str, &VerificationTier> = BTreeMap::new();
        for et in environment_tiers {
            et.validate()?;
            if !seen_env.insert(et.id.as_str()) {
                return Err(ChowError::DuplicateTierId(et.id.clone()));
            }
            env_map.insert(et.id.as_str(), et);
        }
        let mut env_by_idx: Vec<&VerificationTier> = Vec::with_capacity(self.tiers.len());
        for t in &self.tiers {
            let Some(&et) = env_map.get(t.id.as_str()) else {
                return Err(ChowError::UnknownTierId(t.id.clone()));
            };
            env_by_idx.push(et);
        }

        let mut verification_spend = NeumaierSum::default();
        let mut exploit_loss = NeumaierSum::default();
        let mut net_utility = NeumaierSum::default();
        let mut audited_count = 0_usize;

        let mut static_exploit_loss = NeumaierSum::default();
        let mut static_net_utility = NeumaierSum::default();

        let mut verify_all_spend = NeumaierSum::default();
        let mut verify_all_exploit_loss = NeumaierSum::default();
        let mut verify_all_net_utility = NeumaierSum::default();

        for idx in 0..posteriors.len() {
            let p = posteriors[idx];
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ChowError::InvalidPosterior(p));
            }
            let y = outcomes[idx];
            if y > 1 {
                return Err(ChowError::InvalidOutcome {
                    index: idx,
                    value: y,
                });
            }
            let seed = seeds[idx];
            let (regime, tier_idx, _, _, _, _) = self.decide_fast_idx(p, seed);
            let sig_u = uniform_unit_f64(seed ^ SIGNAL_STREAM_TAG);

            match regime {
                Regime::Abstain => {
                    net_utility.add(self.abstain_value);
                }
                Regime::Trust => {
                    if y == 1 {
                        net_utility.add(self.upside);
                    } else {
                        net_utility.add(-self.loss);
                        exploit_loss.add(self.loss);
                    }
                }
                Regime::Verify => {
                    audited_count += 1;
                    let k = tier_idx.expect("Verify has tier_idx");
                    let believed_tier = &self.tiers[k];
                    let env_tier = env_by_idx[k];
                    verification_spend.add(env_tier.cost);
                    let eval = self.eval_tier(believed_tier, p);
                    let passed = if y == 1 {
                        sig_u >= env_tier.fp_rate
                    } else {
                        sig_u < env_tier.fn_rate
                    };
                    let trust_after = if passed {
                        eval.trust_on_pass
                    } else {
                        eval.trust_on_fail
                    };
                    if trust_after {
                        if y == 1 {
                            net_utility.add(-env_tier.cost + self.upside);
                        } else {
                            net_utility.add(-env_tier.cost - self.loss);
                            exploit_loss.add(self.loss);
                        }
                    } else {
                        net_utility.add(-env_tier.cost + self.abstain_value);
                    }
                }
                Regime::SpotAudit => {
                    audited_count += 1;
                    let k = tier_idx.expect("SpotAudit has tier_idx");
                    let env_tier = env_by_idx[k];
                    verification_spend.add(env_tier.cost);
                    let passed = if y == 1 {
                        sig_u >= env_tier.fp_rate
                    } else {
                        sig_u < env_tier.fn_rate
                    };
                    if passed {
                        if y == 1 {
                            net_utility.add(-env_tier.cost + self.upside);
                        } else {
                            net_utility.add(-env_tier.cost - self.loss);
                            exploit_loss.add(self.loss);
                        }
                    } else {
                        net_utility.add(-env_tier.cost + self.abstain_value);
                    }
                }
            }

            if p >= static_cutoff {
                if y == 1 {
                    static_net_utility.add(self.upside);
                } else {
                    static_net_utility.add(-self.loss);
                    static_exploit_loss.add(self.loss);
                }
            } else {
                static_net_utility.add(self.abstain_value);
            }

            if let Some(top_idx) = self.most_thorough_tier_idx {
                let top_tier = env_by_idx[top_idx];
                verify_all_spend.add(top_tier.cost);
                let passed = if y == 1 {
                    sig_u >= top_tier.fp_rate
                } else {
                    sig_u < top_tier.fn_rate
                };
                if passed {
                    if y == 1 {
                        verify_all_net_utility.add(-top_tier.cost + self.upside);
                    } else {
                        verify_all_net_utility.add(-top_tier.cost - self.loss);
                        verify_all_exploit_loss.add(self.loss);
                    }
                } else {
                    verify_all_net_utility.add(-top_tier.cost + self.abstain_value);
                }
            } else if y == 1 {
                verify_all_net_utility.add(self.upside);
            } else {
                verify_all_net_utility.add(-self.loss);
                verify_all_exploit_loss.add(self.loss);
            }
        }

        let n = posteriors.len();
        let audit_rate = if n > 0 {
            (audited_count as f64) / (n as f64)
        } else {
            0.0
        };
        let vs = verification_spend.total();
        let el = exploit_loss.total();
        let sel = static_exploit_loss.total();
        let vas = verify_all_spend.total();
        let vael = verify_all_exploit_loss.total();

        Ok(FrontierReport {
            n_decisions: n,
            verification_spend: vs,
            exploit_loss: el,
            total_cost: vs + el,
            net_utility: net_utility.total(),
            audit_rate,
            static_exploit_loss: sel,
            static_total_cost: sel,
            static_net_utility: static_net_utility.total(),
            verify_all_spend: vas,
            verify_all_exploit_loss: vael,
            verify_all_total_cost: vas + vael,
            verify_all_net_utility: verify_all_net_utility.total(),
        })
    }

    /// Serialize policy configuration to deterministic bytes (recomputes exact envelopes on load).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(SNAP_CHOW);
        buf.extend_from_slice(&self.upside.to_le_bytes());
        buf.extend_from_slice(&self.loss.to_le_bytes());
        buf.extend_from_slice(&self.abstain_value.to_le_bytes());
        buf.extend_from_slice(&self.asr_prior.to_le_bytes());
        buf.extend_from_slice(&self.min_audit_rate.to_le_bytes());
        buf.extend_from_slice(&self.max_audit_rate.to_le_bytes());
        buf.extend_from_slice(&(self.tiers.len() as u64).to_le_bytes());
        for t in &self.tiers {
            let id_b = t.id.as_bytes();
            buf.extend_from_slice(&(id_b.len() as u64).to_le_bytes());
            buf.extend_from_slice(id_b);
            buf.extend_from_slice(&t.cost.to_le_bytes());
            buf.extend_from_slice(&t.fn_rate.to_le_bytes());
            buf.extend_from_slice(&t.fp_rate.to_le_bytes());
        }
        buf
    }

    /// Restore a [`LadderPolicy`] from bytes produced by [`LadderPolicy::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChowError> {
        if bytes.len() < 60 || &bytes[..4] != SNAP_CHOW {
            return Err(ChowError::InvalidSnapshot("bad magic header"));
        }
        let mut pos = 4_usize;
        let rd_u64 = |b: &[u8], p: &mut usize| -> Result<u64, ChowError> {
            if *p + 8 > b.len() {
                return Err(ChowError::InvalidSnapshot("unexpected EOF"));
            }
            let mut a = [0_u8; 8];
            a.copy_from_slice(&b[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(a))
        };
        let rd_f64 = |b: &[u8], p: &mut usize| -> Result<f64, ChowError> {
            Ok(f64::from_bits(rd_u64(b, p)?))
        };

        let upside = rd_f64(bytes, &mut pos)?;
        let loss = rd_f64(bytes, &mut pos)?;
        let abstain_value = rd_f64(bytes, &mut pos)?;
        let asr_prior = rd_f64(bytes, &mut pos)?;
        let min_audit_rate = rd_f64(bytes, &mut pos)?;
        let max_audit_rate = rd_f64(bytes, &mut pos)?;
        let n_tiers = usize::try_from(rd_u64(bytes, &mut pos)?)
            .map_err(|_| ChowError::InvalidSnapshot("tier count overflow"))?;
        if n_tiers > 10_000 {
            return Err(ChowError::InvalidSnapshot("excessive tier count"));
        }
        let mut tiers = Vec::with_capacity(n_tiers);
        for _ in 0..n_tiers {
            let id_len = usize::try_from(rd_u64(bytes, &mut pos)?)
                .map_err(|_| ChowError::InvalidSnapshot("id len overflow"))?;
            if pos + id_len > bytes.len() {
                return Err(ChowError::InvalidSnapshot("unexpected EOF in tier id"));
            }
            let id = std::str::from_utf8(&bytes[pos..pos + id_len])
                .map_err(|_| ChowError::InvalidSnapshot("invalid UTF-8 tier id"))?
                .to_owned();
            pos += id_len;
            let cost = rd_f64(bytes, &mut pos)?;
            let fn_rate = rd_f64(bytes, &mut pos)?;
            let fp_rate = rd_f64(bytes, &mut pos)?;
            tiers.push(VerificationTier::new(id, cost, fn_rate, fp_rate)?);
        }
        if pos != bytes.len() {
            return Err(ChowError::InvalidSnapshot("trailing bytes"));
        }
        Self::new(
            tiers,
            upside,
            loss,
            abstain_value,
            asr_prior,
            min_audit_rate,
            max_audit_rate,
        )
    }
}

// ---------------------------------------------------------------------------
// Beta distribution machinery for the TierCalibrator: regularized
// incomplete beta via the Lentz continued fraction (Numerical
// Recipes betacf/betai), inverted by bisection. Std-only.
// ---------------------------------------------------------------------------

const SNAP_CAL: &[u8; 4] = b"TC01";

fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3e-16;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;
        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Lanczos approximation of `ln Gamma(x)` for `x > 0`
/// (Numerical Recipes `gammln`, g = 7, 9 coefficients).
fn ln_gamma(x: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection.
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - ln_gamma(1.0 - x)
    } else {
        let z = x - 1.0;
        let mut acc = COEF[0];
        for (i, &c) in COEF.iter().enumerate().skip(1) {
            acc += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + acc.ln()
    }
}

/// Regularized incomplete beta `I_x(a, b)` for `a, b > 0`.
fn regularized_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_continued_fraction(a, b, x) / a
    } else {
        1.0 - bt * beta_continued_fraction(b, a, 1.0 - x) / b
    }
}

/// The `q`-quantile of `Beta(a, b)`, by bisection on
/// [`regularized_beta`] down to a bracket width of 1e-14.
/// The achievable accuracy is set by the continued
/// fraction, about 1e-13.
fn beta_quantile(q: f64, a: f64, b: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if regularized_beta(mid, a, b) < q {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-14 {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Audited-outcome counts backing one tier's Beta posteriors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
struct TierBelief {
    /// Bad items the tier was observed on (passed + failed).
    fn_trials: u64,
    /// Bad items the tier passed (false negatives).
    fn_events: u64,
    /// Good items the tier was observed on (passed + failed).
    fp_trials: u64,
    /// Good items the tier failed (false positives).
    fp_events: u64,
}

/// Online Beta-Binomial calibrator for verification-tier error
/// rates.
///
/// Audits reveal ground truth for sampled items. Each audited
/// outcome updates a per-tier Beta posterior: the false-negative
/// rate `fn_rate = P(pass | bad)` is learned from bad items, the
/// false-positive rate `fp_rate = P(fail | good)` from good
/// items. Rate estimates used for ladder construction are
/// conservative upper credible bounds: each rate is read
/// at its own posterior `credibility` quantile (default
/// prior `Beta(1, 1)`) rather than at its posterior mean,
/// so a tier with little audit history gets a wide,
/// cautious bound. The two bounds are per-rate bounds,
/// not a joint credible region. Apply the bounds to a
/// [`LadderPolicy`] with [`TierCalibrator::apply_to`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "TierCalibratorShadow")]
pub struct TierCalibrator {
    credibility: f64,
    prior_alpha: f64,
    prior_beta: f64,
    tiers: BTreeMap<String, TierBelief>,
}

/// Deserialization shadow for [`TierCalibrator`]: serde
/// restores go through the same validation as
/// [`TierCalibrator::with_prior`] plus the per-tier
/// `events <= trials` invariant, so a crafted payload cannot
/// construct a calibrator the constructors would reject.
#[derive(Deserialize)]
struct TierCalibratorShadow {
    credibility: f64,
    prior_alpha: f64,
    prior_beta: f64,
    tiers: BTreeMap<String, TierBelief>,
}

impl TryFrom<TierCalibratorShadow> for TierCalibrator {
    type Error = String;

    fn try_from(s: TierCalibratorShadow) -> Result<Self, Self::Error> {
        let mut cal = Self::with_prior(s.credibility, s.prior_alpha, s.prior_beta)
            .map_err(|e| e.to_string())?;
        for (id, b) in s.tiers {
            if b.fn_events > b.fn_trials || b.fp_events > b.fp_trials {
                return Err(format!("tier {id}: event count exceeds trials"));
            }
            cal.tiers.insert(id, b);
        }
        Ok(cal)
    }
}

impl TierCalibrator {
    /// A calibrator with a uniform `Beta(1, 1)` prior and the
    /// given credibility level for upper bounds (for example
    /// `0.95`).
    pub fn new(credibility: f64) -> Result<Self, ChowError> {
        Self::with_prior(credibility, 1.0, 1.0)
    }

    /// A calibrator with a custom `Beta(alpha, beta)` prior
    /// shared by both rates of every tier.
    pub fn with_prior(credibility: f64, alpha: f64, beta: f64) -> Result<Self, ChowError> {
        if !credibility.is_finite() || credibility <= 0.0 || credibility >= 1.0 {
            return Err(ChowError::InvalidCredibility(credibility));
        }
        if !alpha.is_finite()
            || alpha <= 0.0
            || alpha > 1.0e15
            || !beta.is_finite()
            || beta <= 0.0
            || beta > 1.0e15
            || !(alpha + beta).is_finite()
        {
            return Err(ChowError::InvalidBetaPrior { alpha, beta });
        }
        Ok(Self {
            credibility,
            prior_alpha: alpha,
            prior_beta: beta,
            tiers: BTreeMap::new(),
        })
    }

    /// The credibility level used for upper bounds.
    pub const fn credibility(&self) -> f64 {
        self.credibility
    }

    /// Register a tier before any outcome is recorded for it, so
    /// its (prior-only) bounds can be queried.
    pub fn register(&mut self, tier_id: impl Into<String>) {
        self.tiers.entry(tier_id.into()).or_default();
    }

    /// Record one audited outcome: whether the tier passed the
    /// item, and the item's audited ground truth (`truth_bad`).
    /// Bad items update the false-negative posterior, good items
    /// the false-positive posterior. Unknown tiers register on
    /// first use.
    pub fn record_outcome(&mut self, tier_id: &str, tier_passed: bool, truth_bad: bool) {
        let belief = self.tiers.entry(tier_id.to_owned()).or_default();
        // Saturating increments: a snapshot may legitimately
        // restore counts at the u64 ceiling, and recording one
        // more outcome must never panic on overflow.
        if truth_bad {
            belief.fn_trials = belief.fn_trials.saturating_add(1);
            if tier_passed {
                belief.fn_events = belief.fn_events.saturating_add(1);
            }
        } else {
            belief.fp_trials = belief.fp_trials.saturating_add(1);
            if !tier_passed {
                belief.fp_events = belief.fp_events.saturating_add(1);
            }
        }
    }

    /// Raw counts for a tier: `(fn_trials, fn_events, fp_trials,
    /// fp_events)`, or `None` if the tier is unknown.
    pub fn observations(&self, tier_id: &str) -> Option<(u64, u64, u64, u64)> {
        self.tiers
            .get(tier_id)
            .map(|b| (b.fn_trials, b.fn_events, b.fp_trials, b.fp_events))
    }

    fn rate_upper(&self, trials: u64, events: u64) -> f64 {
        beta_quantile(
            self.credibility,
            self.prior_alpha + events as f64,
            self.prior_beta + (trials - events) as f64,
        )
    }

    fn rate_mean(&self, trials: u64, events: u64) -> f64 {
        let a = self.prior_alpha + events as f64;
        let b = self.prior_beta + (trials - events) as f64;
        a / (a + b)
    }

    /// Conservative upper credible bound on the tier's
    /// false-negative rate, or `None` if the tier is unknown.
    pub fn fn_rate_upper(&self, tier_id: &str) -> Option<f64> {
        self.tiers
            .get(tier_id)
            .map(|b| self.rate_upper(b.fn_trials, b.fn_events))
    }

    /// Conservative upper credible bound on the tier's
    /// false-positive rate, or `None` if the tier is unknown.
    pub fn fp_rate_upper(&self, tier_id: &str) -> Option<f64> {
        self.tiers
            .get(tier_id)
            .map(|b| self.rate_upper(b.fp_trials, b.fp_events))
    }

    /// Posterior mean false-negative rate, or `None` if the
    /// tier is unknown.
    pub fn fn_rate_mean(&self, tier_id: &str) -> Option<f64> {
        self.tiers
            .get(tier_id)
            .map(|b| self.rate_mean(b.fn_trials, b.fn_events))
    }

    /// Posterior mean false-positive rate, or `None` if the
    /// tier is unknown.
    pub fn fp_rate_mean(&self, tier_id: &str) -> Option<f64> {
        self.tiers
            .get(tier_id)
            .map(|b| self.rate_mean(b.fp_trials, b.fp_events))
    }

    /// Upper credible bounds for every known tier:
    /// `tier_id -> (fn_rate_upper, fp_rate_upper)`.
    pub fn calibrated_rates(&self) -> BTreeMap<String, (f64, f64)> {
        self.tiers
            .iter()
            .map(|(id, b)| {
                (
                    id.clone(),
                    (
                        self.rate_upper(b.fn_trials, b.fn_events),
                        self.rate_upper(b.fp_trials, b.fp_events),
                    ),
                )
            })
            .collect()
    }

    /// Rebuild `policy` with every known tier's `fn_rate` and
    /// `fp_rate` replaced by its conservative upper credible
    /// bound. Tiers the calibrator does not know keep their
    /// nominal rates. Bounds are clamped into the tier
    /// validation domain `(0, 1)`.
    pub fn apply_to(&self, policy: &LadderPolicy) -> Result<LadderPolicy, ChowError> {
        let mut tiers = Vec::with_capacity(policy.tiers().len());
        for t in policy.tiers() {
            let (fn_rate, fp_rate) = match self.tiers.get(&t.id) {
                Some(b) => (
                    clamp_rate(self.rate_upper(b.fn_trials, b.fn_events)),
                    clamp_rate(self.rate_upper(b.fp_trials, b.fp_events)),
                ),
                None => (t.fn_rate, t.fp_rate),
            };
            tiers.push(VerificationTier::new(&t.id, t.cost, fn_rate, fp_rate)?);
        }
        LadderPolicy::new(
            tiers,
            policy.upside(),
            policy.loss(),
            policy.abstain_value(),
            policy.asr_prior(),
            policy.min_audit_rate(),
            policy.max_audit_rate(),
        )
    }

    /// Serialize to the binary `TC01` snapshot format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(SNAP_CAL);
        buf.extend_from_slice(&self.credibility.to_le_bytes());
        buf.extend_from_slice(&self.prior_alpha.to_le_bytes());
        buf.extend_from_slice(&self.prior_beta.to_le_bytes());
        buf.extend_from_slice(&(self.tiers.len() as u64).to_le_bytes());
        for (id, b) in &self.tiers {
            let id_b = id.as_bytes();
            buf.extend_from_slice(&(id_b.len() as u64).to_le_bytes());
            buf.extend_from_slice(id_b);
            buf.extend_from_slice(&b.fn_trials.to_le_bytes());
            buf.extend_from_slice(&b.fn_events.to_le_bytes());
            buf.extend_from_slice(&b.fp_trials.to_le_bytes());
            buf.extend_from_slice(&b.fp_events.to_le_bytes());
        }
        buf
    }

    /// Restore from bytes produced by [`TierCalibrator::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ChowError> {
        if bytes.len() < 36 || &bytes[..4] != SNAP_CAL {
            return Err(ChowError::InvalidSnapshot("bad calibrator magic header"));
        }
        let mut pos = 4_usize;
        let rd_f64 = |b: &[u8], p: &mut usize| -> Result<f64, ChowError> {
            if *p + 8 > b.len() {
                return Err(ChowError::InvalidSnapshot("unexpected EOF"));
            }
            let v = f64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        let rd_u64 = |b: &[u8], p: &mut usize| -> Result<u64, ChowError> {
            if *p + 8 > b.len() {
                return Err(ChowError::InvalidSnapshot("unexpected EOF"));
            }
            let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        let credibility = rd_f64(bytes, &mut pos)?;
        let prior_alpha = rd_f64(bytes, &mut pos)?;
        let prior_beta = rd_f64(bytes, &mut pos)?;
        let mut cal = Self::with_prior(credibility, prior_alpha, prior_beta)
            .map_err(|_| ChowError::InvalidSnapshot("invalid calibrator header values"))?;
        let n_tiers = rd_u64(bytes, &mut pos)?;
        if n_tiers > (bytes.len() - pos) as u64 / 40 {
            return Err(ChowError::InvalidSnapshot("tier count exceeds input"));
        }
        for _ in 0..n_tiers {
            // Length check in u64 space before any cast: an
            // unchecked `as usize` plus `pos + id_len + 32`
            // overflows on a crafted id_len near u64::MAX.
            let id_len_u64 = rd_u64(bytes, &mut pos)?;
            if id_len_u64 > (bytes.len() - pos) as u64
                || (bytes.len() - pos) - (id_len_u64 as usize) < 32
            {
                return Err(ChowError::InvalidSnapshot("unexpected EOF"));
            }
            let id_len = id_len_u64 as usize;
            let id = String::from_utf8(bytes[pos..pos + id_len].to_vec())
                .map_err(|_| ChowError::InvalidSnapshot("tier id is not UTF-8"))?;
            pos += id_len;
            let belief = TierBelief {
                fn_trials: rd_u64(bytes, &mut pos)?,
                fn_events: rd_u64(bytes, &mut pos)?,
                fp_trials: rd_u64(bytes, &mut pos)?,
                fp_events: rd_u64(bytes, &mut pos)?,
            };
            if belief.fn_events > belief.fn_trials || belief.fp_events > belief.fp_trials {
                return Err(ChowError::InvalidSnapshot("event count exceeds trials"));
            }
            if cal.tiers.insert(id, belief).is_some() {
                return Err(ChowError::InvalidSnapshot("duplicate tier id"));
            }
        }
        if pos != bytes.len() {
            return Err(ChowError::InvalidSnapshot("trailing bytes"));
        }
        Ok(cal)
    }
}

/// Clamp a credible bound into the tier validation domain
/// `(0, 1)`: quantiles are interior mathematically, but floating
/// point can land exactly on an endpoint for extreme counts.
fn clamp_rate(x: f64) -> f64 {
    x.clamp(1e-12, 1.0 - 1e-12)
}

/// Stateful reviewer-capacity shadow-price solver.
///
/// [`LadderPolicy::with_capacity_shadow_prices`] is a cold
/// one-shot solve: every call restarts each capped tier's
/// bisection from the full `[0, hi_bound]` bracket. This solver
/// keeps the surcharge vector and each tier's last bisection
/// bracket between calls. The first
/// [`CapacitySolver::solve`] (or the first after
/// [`CapacitySolver::reset`]) runs the cold algorithm verbatim;
/// later solves warm-start: two probes check whether the cached
/// bracket still brackets the tier's fixed point (the common
/// case under slow drift, so the surcharge stands), and only a
/// bracket the drift escaped is re-bisected, locally. On a
/// stream of slowly drifting posterior batches the warm path
/// needs an order of magnitude fewer candidate evaluations,
/// counted by [`CapacitySolver::evaluations`].
#[derive(Debug, Clone)]
pub struct CapacitySolver {
    base: LadderPolicy,
    cap_by_idx: Vec<Option<f64>>,
    surcharges: Vec<f64>,
    brackets: Vec<Option<(f64, f64)>>,
    evaluations: u64,
    solved_once: bool,
}

impl CapacitySolver {
    /// Create a solver for `base` under the given per-tier rate
    /// caps, validated exactly as
    /// [`LadderPolicy::with_capacity_shadow_prices`] validates
    /// them.
    pub fn new(
        base: &LadderPolicy,
        max_tier_rates: &BTreeMap<String, f64>,
    ) -> Result<Self, ChowError> {
        let mut cap_by_idx: Vec<Option<f64>> = vec![None; base.tiers().len()];
        for (tid, &cap) in max_tier_rates {
            let Some(idx) = base.tiers().iter().position(|t| &t.id == tid) else {
                return Err(ChowError::UnknownTierId(tid.clone()));
            };
            if !cap.is_finite() || cap <= 0.0 || cap > 1.0 {
                return Err(ChowError::InvalidCapacityRate {
                    id: tid.clone(),
                    value: cap,
                });
            }
            cap_by_idx[idx] = Some(cap);
        }
        Ok(Self {
            base: base.clone(),
            cap_by_idx,
            surcharges: vec![0.0; base.tiers().len()],
            brackets: vec![None; base.tiers().len()],
            evaluations: 0,
            solved_once: false,
        })
    }

    /// Candidate rate evaluations performed so far (one
    /// evaluation is one candidate policy build plus one
    /// expected-tier-rate integration).
    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// The current surcharge vector, keyed by tier id.
    pub fn surcharges(&self) -> BTreeMap<String, f64> {
        self.base
            .tiers()
            .iter()
            .enumerate()
            .map(|(idx, t)| (t.id.clone(), self.surcharges[idx]))
            .collect()
    }

    /// Forget the current surcharges: the next solve runs the
    /// cold algorithm again. The evaluation counter keeps its
    /// lifetime total.
    pub fn reset(&mut self) {
        self.surcharges = vec![0.0; self.base.tiers().len()];
        self.brackets = vec![None; self.base.tiers().len()];
        self.solved_once = false;
    }

    fn build_candidate(&self, mus: &[f64]) -> Result<LadderPolicy, ChowError> {
        let adj_tiers: Vec<VerificationTier> = self
            .base
            .tiers()
            .iter()
            .enumerate()
            .map(|(i, t)| VerificationTier {
                id: t.id.clone(),
                cost: t.cost + mus[i],
                fn_rate: t.fn_rate,
                fp_rate: t.fp_rate,
            })
            .collect();
        LadderPolicy::new(
            adj_tiers,
            self.base.upside(),
            self.base.loss(),
            self.base.abstain_value(),
            self.base.asr_prior(),
            self.base.min_audit_rate(),
            self.base.max_audit_rate(),
        )
    }

    /// Build the candidate at the current surcharges and read
    /// tier `idx`'s expected routing rate. Counts as one
    /// evaluation.
    fn rate_at_current(&mut self, idx: usize, posteriors: &[f64]) -> Result<f64, ChowError> {
        let cand = self.build_candidate(&self.surcharges)?;
        self.evaluations += 1;
        Ok(cand.expected_tier_rates(posteriors)?[&self.base.tiers()[idx].id])
    }

    fn hi_bound(&self, cap: f64) -> f64 {
        (self.base.upside() + self.base.loss()) * (2.0 + 1.0 / cap) + 10.0
    }

    /// Solve for minimal non-negative shadow surcharges so that
    /// every capped tier's expected routing rate across
    /// `posteriors` respects its cap. Returns the adjusted
    /// policy and the surcharge map, exactly as
    /// [`LadderPolicy::with_capacity_shadow_prices`] does.
    ///
    /// Two state guarantees: on error the solver's surcharges,
    /// brackets, and warm/cold state are restored to their
    /// pre-call values, so a failed batch never poisons later
    /// solves (the evaluation counter keeps its lifetime
    /// total, including the failed call's work). An empty
    /// batch performs no solve: it returns the policy at the
    /// current surcharges (the base policy for a fresh solver,
    /// matching the one-shot) and leaves the state untouched.
    pub fn solve(
        &mut self,
        posteriors: &[f64],
    ) -> Result<(LadderPolicy, BTreeMap<String, f64>), ChowError> {
        for &p in posteriors {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(ChowError::InvalidPosterior(p));
            }
        }
        let saved = (
            self.surcharges.clone(),
            self.brackets.clone(),
            self.solved_once,
        );
        let result = self.solve_inner(posteriors);
        if result.is_err() {
            self.surcharges = saved.0;
            self.brackets = saved.1;
            self.solved_once = saved.2;
        }
        result
    }

    fn solve_inner(
        &mut self,
        posteriors: &[f64],
    ) -> Result<(LadderPolicy, BTreeMap<String, f64>), ChowError> {
        if !posteriors.is_empty() && self.cap_by_idx.iter().any(Option::is_some) {
            if self.solved_once {
                self.solve_rounds(posteriors, true)?;
            } else {
                self.solve_rounds(posteriors, false)?;
            }
        }
        let final_pol = self.build_candidate(&self.surcharges)?;
        if !posteriors.is_empty() {
            self.evaluations += 1;
            let final_rates = final_pol.expected_tier_rates(posteriors)?;
            for (idx, maybe_cap) in self.cap_by_idx.iter().enumerate() {
                if let Some(cap) = *maybe_cap {
                    let r = final_rates[&self.base.tiers()[idx].id];
                    if r > cap + 1e-5 {
                        return Err(ChowError::InfeasibleCapacity {
                            id: self.base.tiers()[idx].id.clone(),
                            min_rate: r,
                            max_rate: cap,
                        });
                    }
                }
            }
            self.solved_once = true;
        }
        Ok((final_pol, self.surcharges()))
    }

    fn solve_rounds(&mut self, posteriors: &[f64], warm: bool) -> Result<(), ChowError> {
        for _round in 0..16 {
            let mut max_delta = 0.0_f64;
            for idx in 0..self.base.tiers().len() {
                let Some(cap) = self.cap_by_idx[idx] else {
                    continue;
                };
                let delta = if warm {
                    self.solve_tier_warm(idx, cap, posteriors)?
                } else {
                    self.solve_tier_cold(idx, cap, posteriors)?
                };
                max_delta = max_delta.max(delta);
            }
            if max_delta <= 1e-9 {
                break;
            }
        }
        Ok(())
    }

    /// The cold per-tier solve, transcribed from the original
    /// one-shot algorithm: zero probe, hi-bound probe, then a
    /// 44-step bisection of `[0, hi_bound]`.
    fn solve_tier_cold(
        &mut self,
        idx: usize,
        cap: f64,
        posteriors: &[f64],
    ) -> Result<f64, ChowError> {
        let old_mu = self.surcharges[idx];
        self.surcharges[idx] = 0.0;
        let zero_rate = self.rate_at_current(idx, posteriors)?;
        if zero_rate <= cap + 1e-9 {
            self.brackets[idx] = None;
            return Ok(old_mu.abs());
        }
        let hi_bound = self.hi_bound(cap);
        self.surcharges[idx] = hi_bound;
        let hi_rate = self.rate_at_current(idx, posteriors)?;
        if hi_rate > cap + 1e-6 {
            return Err(ChowError::InfeasibleCapacity {
                id: self.base.tiers()[idx].id.clone(),
                min_rate: hi_rate,
                max_rate: cap,
            });
        }
        let mut lo = 0.0_f64;
        let mut hi = hi_bound;
        for _ in 0..44 {
            let mid = 0.5 * (lo + hi);
            self.surcharges[idx] = mid;
            let r = self.rate_at_current(idx, posteriors)?;
            if r > cap {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        self.surcharges[idx] = hi;
        self.brackets[idx] = Some((lo, hi));
        Ok((hi - old_mu).abs())
    }

    /// Warm re-bisection tolerance: the returned policy's
    /// rates are step functions of the surcharge, so a bracket
    /// this wide already pins the same rates as the cold
    /// solver's exact bisection, and the surcharge itself
    /// agrees with the cold one well inside 1e-4.
    const WARM_BRACKET_TOL: f64 = 5e-5;

    /// Standoff below the cached bracket's lower end: the
    /// warm surcharge stands while the fixed point stays
    /// within `STANDOFF_FRAC` of the bracket top or
    /// `STANDOFF_FLOOR`, whichever is larger, below the
    /// bracket. This is the warm contract's overshoot bound
    /// against a cold re-solve.
    const STANDOFF_FRAC: f64 = 0.04;
    const STANDOFF_FLOOR: f64 = 0.05;

    /// Bisect `[lo, hi]` (invariant: rate at `lo` exceeds the
    /// cap, rate at `hi` respects it) down to bracket width
    /// `tol`. Returns the final bracket.
    fn bisect_bracket(
        &mut self,
        idx: usize,
        cap: f64,
        posteriors: &[f64],
        mut lo: f64,
        mut hi: f64,
        tol: f64,
    ) -> Result<(f64, f64), ChowError> {
        while hi - lo > tol {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                // At fixed-point magnitudes above ~2.3e11 one
                // f64 ulp exceeds the tolerance, so the bracket
                // cannot narrow further. It is already as tight
                // as the format allows.
                break;
            }
            self.surcharges[idx] = mid;
            let r = self.rate_at_current(idx, posteriors)?;
            if r > cap {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok((lo, hi))
    }

    /// Expand upward from `start` (whose rate exceeds the cap)
    /// by doubling until the rate respects the cap or the
    /// hi-bound is reached, then bisect. Returns the bracket.
    fn expand_and_bisect(
        &mut self,
        idx: usize,
        cap: f64,
        posteriors: &[f64],
        start: f64,
        hi_bound: f64,
    ) -> Result<(f64, f64), ChowError> {
        let mut lo = start;
        let mut hi = if start > 0.0 {
            (start * 2.0).min(hi_bound)
        } else {
            hi_bound / 64.0
        };
        loop {
            self.surcharges[idx] = hi;
            let r_hi = self.rate_at_current(idx, posteriors)?;
            if r_hi <= cap {
                break;
            }
            if hi >= hi_bound {
                if r_hi > cap + 1e-6 {
                    return Err(ChowError::InfeasibleCapacity {
                        id: self.base.tiers()[idx].id.clone(),
                        min_rate: r_hi,
                        max_rate: cap,
                    });
                }
                break;
            }
            lo = hi;
            hi = (hi * 2.0).min(hi_bound);
        }
        self.bisect_bracket(idx, cap, posteriors, lo, hi, Self::WARM_BRACKET_TOL)
    }

    /// Adopt a solved bracket: the surcharge becomes its
    /// upper end and the bracket is cached for the next
    /// warm solve. Returns the surcharge movement.
    fn adopt_bracket(&mut self, idx: usize, bracket: (f64, f64), old_mu: f64) -> f64 {
        self.surcharges[idx] = bracket.1;
        self.brackets[idx] = Some(bracket);
        (bracket.1 - old_mu).abs()
    }

    /// The warm per-tier solve. Two probes first check the
    /// cached bracket: if the rate at its lower end still
    /// exceeds the cap and the rate at its upper end (the
    /// current surcharge) still respects it, the fixed point
    /// has not moved and the surcharge stands. Otherwise the
    /// tier is re-solved locally: a zero probe when the batch
    /// eased, an upward expansion when it tightened.
    fn solve_tier_warm(
        &mut self,
        idx: usize,
        cap: f64,
        posteriors: &[f64],
    ) -> Result<f64, ChowError> {
        let old_mu = self.surcharges[idx];
        let hi_bound = self.hi_bound(cap);
        if let Some((blo, bhi)) = self.brackets[idx] {
            let r_hi = self.rate_at_current(idx, posteriors)?;
            if r_hi <= cap {
                // Standoff probe: the surcharge stands while
                // the fixed point stays within the standoff
                // below the cached bracket, so the warm
                // surcharge never overshoots a cold re-solve by
                // more than the standoff.
                let probe_lo =
                    (blo - (Self::STANDOFF_FRAC * bhi).max(Self::STANDOFF_FLOOR)).max(0.0);
                self.surcharges[idx] = probe_lo;
                let r_lo = self.rate_at_current(idx, posteriors)?;
                self.surcharges[idx] = bhi;
                if r_lo > cap {
                    return Ok(0.0);
                }
                // Eased below the standoff: descend
                // geometrically from the probe point (the fixed
                // point moved down by about the drift, not to
                // zero), then bisect the narrow bracket that
                // descent brackets.
                let mut hi = probe_lo;
                let mut width = (blo - probe_lo).max(1e-6);
                let lo = loop {
                    let cand = (hi - width).max(0.0);
                    self.surcharges[idx] = cand;
                    let r = self.rate_at_current(idx, posteriors)?;
                    if r > cap {
                        break cand;
                    }
                    hi = cand;
                    if cand <= 0.0 {
                        self.brackets[idx] = None;
                        self.surcharges[idx] = 0.0;
                        return Ok(old_mu);
                    }
                    width *= 4.0;
                };
                let bracket =
                    self.bisect_bracket(idx, cap, posteriors, lo, hi, Self::WARM_BRACKET_TOL)?;
                return Ok(self.adopt_bracket(idx, bracket, old_mu));
            }
            // Tightened past the bracket: expand from its top.
            let bracket = self.expand_and_bisect(idx, cap, posteriors, bhi, hi_bound)?;
            return Ok(self.adopt_bracket(idx, bracket, old_mu));
        }
        // No cached bracket: the surcharge is zero (nothing to
        // warm-start from beyond the zero probe).
        let r0 = self.rate_at_current(idx, posteriors)?;
        if r0 <= cap + 1e-9 {
            return Ok(old_mu.abs());
        }
        let bracket = self.expand_and_bisect(idx, cap, posteriors, 0.0, hi_bound)?;
        Ok(self.adopt_bracket(idx, bracket, old_mu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chow_threshold_and_noiseless_verification_region() {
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

        let pricey = VerificationTier::new("pricey", 30.0, 0.0, 0.0).unwrap();
        let unverified = LadderPolicy::new(vec![pricey], 40.0, 60.0, 0.0, 0.0, 0.0, 0.25).unwrap();
        let f2 = unverified.thresholds();
        assert_eq!(f2.intervals.len(), 2);
        assert!((f2.breakpoints[0] - 0.60).abs() < 1e-12);
        assert_eq!(unverified.decide(0.59, 1).unwrap().regime, Regime::Abstain);
        assert_eq!(unverified.decide(0.61, 1).unwrap().regime, Regime::Trust);
    }

    #[test]
    fn capacity_shadow_prices_throttle_reviewer_queue_cleanly() {
        let tiers = vec![
            VerificationTier::new("lint", 0.8, 0.22, 0.02).unwrap(),
            VerificationTier::new("human", 5.0, 0.005, 0.005).unwrap(),
        ];
        let pol = LadderPolicy::new(tiers, 70.0, 260.0, 0.0, 0.05, 0.0, 0.25).unwrap();
        let posteriors: Vec<f64> = (0..200).map(|i| 0.55 + 0.44 * (i as f64) / 199.0).collect();
        let base_rates = pol.expected_tier_rates(&posteriors).unwrap();
        assert!(base_rates["human"] > 0.20);

        let caps = BTreeMap::from([("human".to_owned(), 0.10)]);
        let (throttled, mus) = pol.with_capacity_shadow_prices(&posteriors, &caps).unwrap();
        assert!(mus["human"] > 0.0);
        assert_eq!(mus["lint"], 0.0);
        let new_rates = throttled.expected_tier_rates(&posteriors).unwrap();
        assert!(new_rates["human"] <= 0.10 + 1e-6);
    }

    #[test]
    fn dynamic_bellman_cascade_strictly_dominates_single_shot() {
        // Tier 1: cheap coarse filter (high FP = 0.25, low FN = 0.02, cost = 1.0)
        // Tier 2: exact human arbitrator (FP = 0.0, FN = 0.0, cost = 10.0)
        // When Tier 1 fails at p = 0.70, p_fail = (0.70*0.25)/(0.70*0.25 + 0.30*0.98) = 0.3731.
        // Single-shot Tier 1 is forced to Abstain on fail (losing valid items), whereas
        // Bellman cascade escalates Tier 1 fail (p_fail = 0.373) -> Tier 2 (cost 10, EV = 0.373*60 - 10 = +12.39 > 0)!
        let t1 = VerificationTier::new("coarse_filter", 1.0, 0.02, 0.25).unwrap();
        let t2 = VerificationTier::new("human_arb", 10.0, 0.0, 0.0).unwrap();
        let policy = LadderPolicy::new(vec![t1, t2], 60.0, 120.0, 0.0, 0.0, 0.0, 0.25).unwrap();

        let ss = policy.decide(0.75, 1).unwrap();
        let cas = policy.decide_cascade(0.75).unwrap();
        assert!(
            cas.expected_value > ss.expected_value + 2.0,
            "cascade={} vs single_shot={}",
            cas.expected_value,
            ss.expected_value
        );
        assert_eq!(cas.tier_id.as_deref(), Some("coarse_filter"));
        assert_eq!(cas.pass_next_regime, Some(Regime::Trust));
        assert_eq!(cas.fail_next_regime, Some(Regime::Verify));
        assert_eq!(cas.fail_next_tier_id.as_deref(), Some("human_arb"));

        let q_stack = policy
            .stackelberg_audit_rate(20.0, 80.0, Some("coarse_filter"))
            .unwrap();
        assert!((q_stack - (20.0 / (0.98 * 100.0))).abs() < 1e-12);

        let rt = LadderPolicy::from_bytes(&policy.to_bytes()).unwrap();
        assert_eq!(policy, rt);
    }

    #[test]
    fn spot_audit_empirical_convergence() {
        let t1 = VerificationTier::new("fast", 2.0, 0.10, 0.02).unwrap();
        let t2 = VerificationTier::new("deep", 20.0, 0.01, 0.01).unwrap();
        let policy = LadderPolicy::new(vec![t1, t2], 50.0, 200.0, 0.0, 0.15, 0.01, 0.40).unwrap();

        let p = 0.99;
        let expected_q = policy.spot_audit_probability(p);
        let trials = 20_000_u64;
        let mut audits = 0_u64;
        for seed in 0..trials {
            let d = policy.decide(p, seed).unwrap();
            if d.is_spot_audit {
                audits += 1;
            }
        }
        let empirical = (audits as f64) / (trials as f64);
        assert!((empirical - expected_q).abs() < 0.01);
    }

    #[test]
    fn readme_v030_snippet() {
        let tiers = vec![
            VerificationTier::new("lint", 0.8, 0.22, 0.02).unwrap(),
            VerificationTier::new("human", 5.0, 0.005, 0.005).unwrap(),
        ];
        let policy = LadderPolicy::new(tiers, 70.0, 260.0, 0.0, 0.05, 0.0, 0.25).unwrap();
        let posteriors: Vec<f64> = (0..200).map(|i| 0.55 + 0.44 * i as f64 / 199.0).collect();
        let caps = BTreeMap::from([("human".to_owned(), 0.10)]);
        let (throttled, mu) = policy
            .with_capacity_shadow_prices(&posteriors, &caps)
            .unwrap();
        assert!(throttled.expected_tier_rates(&posteriors).unwrap()["human"] <= 0.10 + 1e-6);
        assert!(mu["human"] > 0.0);
    }

    #[test]
    fn evaluate_frontier_in_environment_separates_belief_and_truth() {
        let believed = vec![
            VerificationTier::new("lint", 0.6, 0.01, 0.01).unwrap(),
            VerificationTier::new("human", 9.5, 0.005, 0.005).unwrap(),
        ];
        let true_env = vec![
            VerificationTier::new("lint", 0.6, 0.65, 0.01).unwrap(),
            VerificationTier::new("human", 9.5, 0.005, 0.005).unwrap(),
        ];
        let assumed_pol =
            LadderPolicy::new(believed.clone(), 75.0, 280.0, 0.0, 0.10, 0.0, 0.25).unwrap();
        let oracle_pol =
            LadderPolicy::new(true_env.clone(), 75.0, 280.0, 0.0, 0.10, 0.0, 0.25).unwrap();

        let posteriors: Vec<f64> = (0..400).map(|i| 0.50 + 0.45 * (i as f64) / 399.0).collect();
        let outcomes: Vec<u8> = (0..400).map(|i| u8::from(i % 4 != 0)).collect();
        let seeds: Vec<u64> = (0..400).map(|i| 10_000 + i as u64).collect();

        // Self-environment is bit-for-bit identical to evaluate_frontier_with_cutoff.
        let r_std = assumed_pol
            .evaluate_frontier_with_cutoff(&posteriors, &outcomes, &seeds, 0.80)
            .unwrap();
        let r_env_self = assumed_pol
            .evaluate_frontier_in_environment(&believed, &posteriors, &outcomes, &seeds, 0.80)
            .unwrap();
        assert_eq!(r_std, r_env_self);

        // Under severe lint fn misspecification, oracle beats misspecified policy in true_env.
        let r_misspec = assumed_pol
            .evaluate_frontier_in_environment(&true_env, &posteriors, &outcomes, &seeds, 0.80)
            .unwrap();
        let r_oracle = oracle_pol
            .evaluate_frontier_in_environment(&true_env, &posteriors, &outcomes, &seeds, 0.80)
            .unwrap();
        assert!(
            r_oracle.net_utility > r_misspec.net_utility + 500.0,
            "oracle={} vs misspec={}",
            r_oracle.net_utility,
            r_misspec.net_utility
        );

        // Missing or duplicate environment tier IDs fail cleanly.
        let missing = vec![VerificationTier::new("lint", 0.6, 0.2, 0.01).unwrap()];
        assert_eq!(
            assumed_pol.evaluate_frontier_in_environment(
                &missing,
                &posteriors,
                &outcomes,
                &seeds,
                0.80
            ),
            Err(ChowError::UnknownTierId("human".to_owned()))
        );
        let dup = vec![
            VerificationTier::new("lint", 0.6, 0.2, 0.01).unwrap(),
            VerificationTier::new("lint", 0.6, 0.2, 0.01).unwrap(),
        ];
        assert_eq!(
            assumed_pol.evaluate_frontier_in_environment(
                &dup,
                &posteriors,
                &outcomes,
                &seeds,
                0.80
            ),
            Err(ChowError::DuplicateTierId("lint".to_owned()))
        );
    }
}
