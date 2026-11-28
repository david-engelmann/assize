#![forbid(unsafe_code)]
//! Costly state verification ladders, Smallwood–Sondik dynamic Bellman cascades, and
//! Stackelberg / minimax randomized spot-audit scheduling.
//!
//! `assize` solves both the single-shot Townsend (1979) verification envelope and the
//! multi-stage dynamic Bellman escalation envelope over an ordered ladder of noisy inspection
//! tiers ([`VerificationTier`]), paired with deterministic `SplitMix64` spot-audits (`SpotAudit`)
//! in the trust regime.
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
//! let cascade = policy.decide_cascade(0.78).unwrap();
//! assert!(cascade.expected_value >= decision.expected_value - 1e-12);
//! ```

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

const TIE_EPS: f64 = 1e-13;
const INTERVAL_EPS: f64 = 1e-12;
const SIGNAL_STREAM_TAG: u64 = 0xd1b5_4a32_d192_ed03;
const SNAP_ASSIZE: &[u8; 4] = b"AS02";

/// Errors returned by `assize` constructors, decision dispatch, and evaluation routines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AssizeError {
    #[error("tier id must be non-empty")]
    EmptyTierId,
    #[error("duplicate tier id: {0}")]
    DuplicateTierId(String),
    #[error("unknown tier id: '{0}'")]
    UnknownTierId(String),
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
    #[error("invalid Stackelberg parameters: {0}")]
    InvalidStackelbergParams(&'static str),
    #[error("invalid max audit rate for tier '{id}': {value} (must be finite and in (0, 1])")]
    InvalidCapacityRate { id: String, value: f64 },
    #[error(
        "infeasible capacity cap for tier '{id}': min achievable audit rate {min_rate:.6} exceeds cap {max_rate:.6}"
    )]
    InfeasibleCapacity {
        id: String,
        min_rate: f64,
        max_rate: f64,
    },
    #[error(
        "mismatched input slice lengths: posteriors={posteriors}, outcomes={outcomes}, seeds={seeds}"
    )]
    LengthMismatch {
        posteriors: usize,
        outcomes: usize,
        seeds: usize,
    },
    #[error("invalid or corrupted binary snapshot: {0}")]
    InvalidSnapshot(&'static str),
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
    pub id: String,
    pub cost: f64,
    pub fn_rate: f64,
    pub fp_rate: f64,
}

impl VerificationTier {
    /// Construct and validate a verification tier.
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

/// Realized single-shot or spot-audit decision returned by [`LadderPolicy::decide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub regime: Regime,
    pub tier_id: Option<String>,
    pub is_spot_audit: bool,
    pub audit_probability: f64,
    pub expected_value: f64,
    pub expected_residual_loss: f64,
}

/// Dynamic multi-stage Bellman cascade routing decision returned by [`LadderPolicy::decide_cascade`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CascadeDecision {
    pub regime: Regime,
    pub tier_id: Option<String>,
    pub expected_value: f64,
    pub single_shot_gain: f64,
    pub pass_posterior: Option<f64>,
    pub fail_posterior: Option<f64>,
    pub pass_next_regime: Option<Regime>,
    pub pass_next_tier_id: Option<String>,
    pub fail_next_regime: Option<Regime>,
    pub fail_next_tier_id: Option<String>,
}

/// One exact affine segment on an upper-envelope policy frontier over `p in [0, 1]`.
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
            VerificationTier::new(&tier.id, tier.cost, tier.fn_rate, tier.fp_rate)?;
            if !seen.insert(tier.id.clone()) {
                return Err(AssizeError::DuplicateTierId(tier.id.clone()));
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
    ) -> Result<f64, AssizeError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(AssizeError::InvalidPosterior(posterior));
        }
        let Some(tier) = self.tiers.iter().find(|t| t.id == tier_id) else {
            return Err(AssizeError::UnknownTierId(tier_id.to_owned()));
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
    ) -> Result<f64, AssizeError> {
        if !attacker_gain.is_finite() || attacker_gain <= 0.0 {
            return Err(AssizeError::InvalidStackelbergParams(
                "attacker_gain must be finite and > 0",
            ));
        }
        if !catch_penalty.is_finite() || catch_penalty < 0.0 {
            return Err(AssizeError::InvalidStackelbergParams(
                "catch_penalty must be finite and >= 0",
            ));
        }
        let tier = match tier_id {
            Some(tid) => self
                .tiers
                .iter()
                .find(|t| t.id == tid)
                .ok_or_else(|| AssizeError::UnknownTierId(tid.to_owned()))?,
            None => {
                let Some(k_star) = self.cheapest_tier_idx else {
                    return Err(AssizeError::InvalidStackelbergParams(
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
    pub fn decide(&self, posterior: f64, rng_seed: u64) -> Result<Decision, AssizeError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(AssizeError::InvalidPosterior(posterior));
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
    ) -> Result<Vec<Decision>, AssizeError> {
        if posteriors.len() != rng_seeds.len() {
            return Err(AssizeError::LengthMismatch {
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
    pub fn decide_cascade(&self, posterior: f64) -> Result<CascadeDecision, AssizeError> {
        if !posterior.is_finite() || !(0.0..=1.0).contains(&posterior) {
            return Err(AssizeError::InvalidPosterior(posterior));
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
    ) -> Result<BTreeMap<String, f64>, AssizeError> {
        for &p in posteriors {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(AssizeError::InvalidPosterior(p));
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
    ) -> Result<(Self, BTreeMap<String, f64>), AssizeError> {
        for &p in posteriors {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(AssizeError::InvalidPosterior(p));
            }
        }
        let mut cap_by_idx: Vec<Option<f64>> = vec![None; self.tiers.len()];
        for (tid, &cap) in max_tier_rates {
            let Some(idx) = self.tiers.iter().position(|t| &t.id == tid) else {
                return Err(AssizeError::UnknownTierId(tid.clone()));
            };
            if !cap.is_finite() || cap <= 0.0 || cap > 1.0 {
                return Err(AssizeError::InvalidCapacityRate {
                    id: tid.clone(),
                    value: cap,
                });
            }
            cap_by_idx[idx] = Some(cap);
        }

        let mut surcharges = vec![0.0_f64; self.tiers.len()];
        let build_candidate = |mus: &[f64]| -> Result<Self, AssizeError> {
            let adj_tiers: Vec<VerificationTier> = self
                .tiers
                .iter()
                .enumerate()
                .map(|(i, t)| VerificationTier {
                    id: t.id.clone(),
                    cost: t.cost + mus[i],
                    fn_rate: t.fn_rate,
                    fp_rate: t.fp_rate,
                })
                .collect();
            Self::new(
                adj_tiers,
                self.upside,
                self.loss,
                self.abstain_value,
                self.asr_prior,
                self.min_audit_rate,
                self.max_audit_rate,
            )
        };

        if !posteriors.is_empty() && cap_by_idx.iter().any(Option::is_some) {
            for _round in 0..16 {
                let mut max_delta = 0.0_f64;
                for idx in 0..self.tiers.len() {
                    let Some(cap) = cap_by_idx[idx] else {
                        continue;
                    };
                    let old_mu = surcharges[idx];
                    surcharges[idx] = 0.0;
                    let zero_pol = build_candidate(&surcharges)?;
                    let zero_rate = zero_pol.expected_tier_rates(posteriors)?[&self.tiers[idx].id];
                    if zero_rate <= cap + 1e-9 {
                        max_delta = max_delta.max(old_mu.abs());
                        continue;
                    }

                    let hi_bound = (self.upside + self.loss) * (2.0 + 1.0 / cap) + 10.0;
                    surcharges[idx] = hi_bound;
                    let hi_pol = build_candidate(&surcharges)?;
                    let hi_rate = hi_pol.expected_tier_rates(posteriors)?[&self.tiers[idx].id];
                    if hi_rate > cap + 1e-6 {
                        return Err(AssizeError::InfeasibleCapacity {
                            id: self.tiers[idx].id.clone(),
                            min_rate: hi_rate,
                            max_rate: cap,
                        });
                    }

                    let mut lo = 0.0_f64;
                    let mut hi = hi_bound;
                    for _ in 0..44 {
                        let mid = 0.5 * (lo + hi);
                        surcharges[idx] = mid;
                        let cand = build_candidate(&surcharges)?;
                        let r = cand.expected_tier_rates(posteriors)?[&self.tiers[idx].id];
                        if r > cap {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    surcharges[idx] = hi;
                    max_delta = max_delta.max((hi - old_mu).abs());
                }
                if max_delta <= 1e-9 {
                    break;
                }
            }
        }

        let final_pol = build_candidate(&surcharges)?;
        if !posteriors.is_empty() {
            let final_rates = final_pol.expected_tier_rates(posteriors)?;
            for (idx, maybe_cap) in cap_by_idx.iter().enumerate() {
                if let Some(cap) = *maybe_cap {
                    let r = final_rates[&self.tiers[idx].id];
                    if r > cap + 1e-5 {
                        return Err(AssizeError::InfeasibleCapacity {
                            id: self.tiers[idx].id.clone(),
                            min_rate: r,
                            max_rate: cap,
                        });
                    }
                }
            }
        }

        let mut shadow_map = BTreeMap::new();
        for (idx, t) in self.tiers.iter().enumerate() {
            shadow_map.insert(t.id.clone(), surcharges[idx]);
        }
        Ok((final_pol, shadow_map))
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
    ) -> Result<FrontierReport, AssizeError> {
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
                return Err(AssizeError::InvalidPosterior(p));
            }
            let y = outcomes[idx];
            if y > 1 {
                return Err(AssizeError::InvalidOutcome {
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
                    let tier = &self.tiers[tier_idx.expect("Verify has tier_idx")];
                    verification_spend.add(tier.cost);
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
                            net_utility.add(-tier.cost + self.upside);
                        } else {
                            net_utility.add(-tier.cost - self.loss);
                            exploit_loss.add(self.loss);
                        }
                    } else {
                        net_utility.add(-tier.cost + self.abstain_value);
                    }
                }
                Regime::SpotAudit => {
                    audited_count += 1;
                    let tier = &self.tiers[tier_idx.expect("SpotAudit has tier_idx")];
                    verification_spend.add(tier.cost);
                    let passed = if y == 1 {
                        sig_u >= tier.fp_rate
                    } else {
                        sig_u < tier.fn_rate
                    };
                    if passed {
                        if y == 1 {
                            net_utility.add(-tier.cost + self.upside);
                        } else {
                            net_utility.add(-tier.cost - self.loss);
                            exploit_loss.add(self.loss);
                        }
                    } else {
                        net_utility.add(-tier.cost + self.abstain_value);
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
                let top_tier = &self.tiers[top_idx];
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
        buf.extend_from_slice(SNAP_ASSIZE);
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
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AssizeError> {
        if bytes.len() < 60 || &bytes[..4] != SNAP_ASSIZE {
            return Err(AssizeError::InvalidSnapshot("bad magic header"));
        }
        let mut pos = 4_usize;
        let rd_u64 = |b: &[u8], p: &mut usize| -> Result<u64, AssizeError> {
            if *p + 8 > b.len() {
                return Err(AssizeError::InvalidSnapshot("unexpected EOF"));
            }
            let mut a = [0_u8; 8];
            a.copy_from_slice(&b[*p..*p + 8]);
            *p += 8;
            Ok(u64::from_le_bytes(a))
        };
        let rd_f64 = |b: &[u8], p: &mut usize| -> Result<f64, AssizeError> {
            Ok(f64::from_bits(rd_u64(b, p)?))
        };

        let upside = rd_f64(bytes, &mut pos)?;
        let loss = rd_f64(bytes, &mut pos)?;
        let abstain_value = rd_f64(bytes, &mut pos)?;
        let asr_prior = rd_f64(bytes, &mut pos)?;
        let min_audit_rate = rd_f64(bytes, &mut pos)?;
        let max_audit_rate = rd_f64(bytes, &mut pos)?;
        let n_tiers = usize::try_from(rd_u64(bytes, &mut pos)?)
            .map_err(|_| AssizeError::InvalidSnapshot("tier count overflow"))?;
        if n_tiers > 10_000 {
            return Err(AssizeError::InvalidSnapshot("excessive tier count"));
        }
        let mut tiers = Vec::with_capacity(n_tiers);
        for _ in 0..n_tiers {
            let id_len = usize::try_from(rd_u64(bytes, &mut pos)?)
                .map_err(|_| AssizeError::InvalidSnapshot("id len overflow"))?;
            if pos + id_len > bytes.len() {
                return Err(AssizeError::InvalidSnapshot("unexpected EOF in tier id"));
            }
            let id = std::str::from_utf8(&bytes[pos..pos + id_len])
                .map_err(|_| AssizeError::InvalidSnapshot("invalid UTF-8 tier id"))?
                .to_owned();
            pos += id_len;
            let cost = rd_f64(bytes, &mut pos)?;
            let fn_rate = rd_f64(bytes, &mut pos)?;
            let fp_rate = rd_f64(bytes, &mut pos)?;
            tiers.push(VerificationTier::new(id, cost, fn_rate, fp_rate)?);
        }
        if pos != bytes.len() {
            return Err(AssizeError::InvalidSnapshot("trailing bytes"));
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
}
