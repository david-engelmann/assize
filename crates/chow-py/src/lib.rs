#![warn(missing_docs)]
//! Python bindings for the `chow` costly state verification and spot-audit scheduler.

use chow::{
    CapacitySolver as CoreCapacitySolver, CascadeDecision as CoreCascadeDecision, ChowError,
    Decision as CoreDecision, FrontierReport as CoreFrontierReport,
    LadderPolicy as CoreLadderPolicy, PolicyFrontier as CorePolicyFrontier,
    RegimeInterval as CoreRegimeInterval, TierCalibrator as CoreTierCalibrator,
    VerificationTier as CoreVerificationTier,
};
use std::collections::BTreeMap;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn to_py_err(err: ChowError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn check_u64_seed(seed: i128) -> PyResult<u64> {
    u64::try_from(seed)
        .map_err(|_| PyValueError::new_err(format!("rng_seed out of u64 range: {seed}")))
}

/// One inspection tier with its cost and false-negative / false-positive rates.
#[pyclass(name = "VerificationTier", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyVerificationTier {
    pub(crate) inner: CoreVerificationTier,
}

#[pymethods]
impl PyVerificationTier {
    #[new]
    #[pyo3(signature = (id, cost, fn_rate=0.0, fp_rate=0.0))]
    fn new(id: String, cost: f64, fn_rate: f64, fp_rate: f64) -> PyResult<Self> {
        let inner = CoreVerificationTier::new(id, cost, fn_rate, fp_rate).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn cost(&self) -> f64 {
        self.inner.cost
    }

    #[getter]
    fn fn_rate(&self) -> f64 {
        self.inner.fn_rate
    }

    #[getter]
    fn fp_rate(&self) -> f64 {
        self.inner.fp_rate
    }

    fn __repr__(&self) -> String {
        format!(
            "VerificationTier(id={:?}, cost={}, fn_rate={}, fp_rate={})",
            self.inner.id, self.inner.cost, self.inner.fn_rate, self.inner.fp_rate
        )
    }
}

/// Single-shot routing decision returned by `LadderPolicy.decide`.
#[pyclass(name = "Decision", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyDecision {
    inner: CoreDecision,
}

#[pymethods]
impl PyDecision {
    #[getter]
    fn regime(&self) -> &'static str {
        self.inner.regime.as_str()
    }

    #[getter]
    fn tier_id(&self) -> Option<&str> {
        self.inner.tier_id.as_deref()
    }

    #[getter]
    fn is_spot_audit(&self) -> bool {
        self.inner.is_spot_audit
    }

    #[getter]
    fn audit_probability(&self) -> f64 {
        self.inner.audit_probability
    }

    #[getter]
    fn expected_value(&self) -> f64 {
        self.inner.expected_value
    }

    #[getter]
    fn expected_residual_loss(&self) -> f64 {
        self.inner.expected_residual_loss
    }

    fn __repr__(&self) -> String {
        format!(
            "Decision(regime={:?}, tier_id={:?}, is_spot_audit={}, audit_probability={:.6}, expected_value={:.6}, expected_residual_loss={:.6})",
            self.inner.regime.as_str(),
            self.inner.tier_id,
            self.inner.is_spot_audit,
            self.inner.audit_probability,
            self.inner.expected_value,
            self.inner.expected_residual_loss
        )
    }
}

/// Multi-stage Bellman cascade routing decision returned by `LadderPolicy.decide_cascade`.
#[pyclass(name = "CascadeDecision", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCascadeDecision {
    inner: CoreCascadeDecision,
}

#[pymethods]
impl PyCascadeDecision {
    #[getter]
    fn regime(&self) -> &'static str {
        self.inner.regime.as_str()
    }

    #[getter]
    fn tier_id(&self) -> Option<&str> {
        self.inner.tier_id.as_deref()
    }

    #[getter]
    fn expected_value(&self) -> f64 {
        self.inner.expected_value
    }

    #[getter]
    fn single_shot_gain(&self) -> f64 {
        self.inner.single_shot_gain
    }

    #[getter]
    fn pass_posterior(&self) -> Option<f64> {
        self.inner.pass_posterior
    }

    #[getter]
    fn fail_posterior(&self) -> Option<f64> {
        self.inner.fail_posterior
    }

    #[getter]
    fn pass_next_regime(&self) -> Option<&'static str> {
        self.inner.pass_next_regime.map(|r| r.as_str())
    }

    #[getter]
    fn pass_next_tier_id(&self) -> Option<&str> {
        self.inner.pass_next_tier_id.as_deref()
    }

    #[getter]
    fn fail_next_regime(&self) -> Option<&'static str> {
        self.inner.fail_next_regime.map(|r| r.as_str())
    }

    #[getter]
    fn fail_next_tier_id(&self) -> Option<&str> {
        self.inner.fail_next_tier_id.as_deref()
    }

    fn __repr__(&self) -> String {
        format!(
            "CascadeDecision(regime={:?}, tier_id={:?}, expected_value={:.6}, single_shot_gain={:.6})",
            self.inner.regime.as_str(),
            self.inner.tier_id,
            self.inner.expected_value,
            self.inner.single_shot_gain
        )
    }
}

/// One affine expected-value segment of a `PolicyFrontier` over `p in [0, 1]`.
#[pyclass(name = "RegimeInterval", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRegimeInterval {
    inner: CoreRegimeInterval,
}

#[pymethods]
impl PyRegimeInterval {
    #[getter]
    fn p_low(&self) -> f64 {
        self.inner.p_low
    }

    #[getter]
    fn p_high(&self) -> f64 {
        self.inner.p_high
    }

    #[getter]
    fn regime(&self) -> &'static str {
        self.inner.regime.as_str()
    }

    #[getter]
    fn tier_id(&self) -> Option<&str> {
        self.inner.tier_id.as_deref()
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }

    #[getter]
    fn slope(&self) -> f64 {
        self.inner.slope
    }

    fn __repr__(&self) -> String {
        format!(
            "RegimeInterval(p_low={:.6}, p_high={:.6}, regime={:?}, tier_id={:?})",
            self.inner.p_low,
            self.inner.p_high,
            self.inner.regime.as_str(),
            self.inner.tier_id
        )
    }
}

/// Exact piecewise-linear upper-envelope frontier returned by `thresholds` or `cascade_thresholds`.
#[pyclass(name = "PolicyFrontier", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyPolicyFrontier {
    inner: CorePolicyFrontier,
}

#[pymethods]
impl PyPolicyFrontier {
    #[getter]
    fn intervals(&self) -> Vec<PyRegimeInterval> {
        self.inner
            .intervals
            .iter()
            .cloned()
            .map(|inner| PyRegimeInterval { inner })
            .collect()
    }

    #[getter]
    fn breakpoints(&self) -> Vec<f64> {
        self.inner.breakpoints.clone()
    }

    #[getter]
    fn chow_threshold(&self) -> f64 {
        self.inner.chow_threshold
    }

    fn __repr__(&self) -> String {
        format!(
            "PolicyFrontier(intervals={}, breakpoints={:?}, chow_threshold={:.6})",
            self.inner.intervals.len(),
            self.inner.breakpoints,
            self.inner.chow_threshold
        )
    }
}

/// Counterfactual replay summary comparing the ladder against static-cutoff and verify-all baselines.
#[pyclass(name = "FrontierReport", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyFrontierReport {
    inner: CoreFrontierReport,
}

#[pymethods]
impl PyFrontierReport {
    #[getter]
    fn n_decisions(&self) -> usize {
        self.inner.n_decisions
    }

    #[getter]
    fn verification_spend(&self) -> f64 {
        self.inner.verification_spend
    }

    #[getter]
    fn exploit_loss(&self) -> f64 {
        self.inner.exploit_loss
    }

    #[getter]
    fn total_cost(&self) -> f64 {
        self.inner.total_cost
    }

    #[getter]
    fn net_utility(&self) -> f64 {
        self.inner.net_utility
    }

    #[getter]
    fn audit_rate(&self) -> f64 {
        self.inner.audit_rate
    }

    #[getter]
    fn static_exploit_loss(&self) -> f64 {
        self.inner.static_exploit_loss
    }

    #[getter]
    fn static_total_cost(&self) -> f64 {
        self.inner.static_total_cost
    }

    #[getter]
    fn static_net_utility(&self) -> f64 {
        self.inner.static_net_utility
    }

    #[getter]
    fn verify_all_spend(&self) -> f64 {
        self.inner.verify_all_spend
    }

    #[getter]
    fn verify_all_exploit_loss(&self) -> f64 {
        self.inner.verify_all_exploit_loss
    }

    #[getter]
    fn verify_all_total_cost(&self) -> f64 {
        self.inner.verify_all_total_cost
    }

    #[getter]
    fn verify_all_net_utility(&self) -> f64 {
        self.inner.verify_all_net_utility
    }

    fn __repr__(&self) -> String {
        format!(
            "FrontierReport(n_decisions={}, verification_spend={:.2}, exploit_loss={:.2}, net_utility={:.2})",
            self.inner.n_decisions,
            self.inner.verification_spend,
            self.inner.exploit_loss,
            self.inner.net_utility
        )
    }
}

/// Multi-tier costly verification, Bellman cascade, and spot-audit policy.
#[pyclass(name = "LadderPolicy", module = "chow", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyLadderPolicy {
    inner: CoreLadderPolicy,
}

#[pymethods]
impl PyLadderPolicy {
    #[new]
    #[pyo3(signature = (tiers, upside, loss, abstain_value=0.0, asr_prior=0.0, min_audit_rate=0.0, max_audit_rate=0.25))]
    fn new(
        tiers: Vec<PyVerificationTier>,
        upside: f64,
        loss: f64,
        abstain_value: f64,
        asr_prior: f64,
        min_audit_rate: f64,
        max_audit_rate: f64,
    ) -> PyResult<Self> {
        let core_tiers = tiers.into_iter().map(|t| t.inner).collect();
        let inner = CoreLadderPolicy::new(
            core_tiers,
            upside,
            loss,
            abstain_value,
            asr_prior,
            min_audit_rate,
            max_audit_rate,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn tiers(&self) -> Vec<PyVerificationTier> {
        self.inner
            .tiers()
            .iter()
            .cloned()
            .map(|inner| PyVerificationTier { inner })
            .collect()
    }

    #[getter]
    fn upside(&self) -> f64 {
        self.inner.upside()
    }

    #[getter]
    fn loss(&self) -> f64 {
        self.inner.loss()
    }

    #[getter]
    fn abstain_value(&self) -> f64 {
        self.inner.abstain_value()
    }

    #[getter]
    fn asr_prior(&self) -> f64 {
        self.inner.asr_prior()
    }

    #[getter]
    fn min_audit_rate(&self) -> f64 {
        self.inner.min_audit_rate()
    }

    #[getter]
    fn max_audit_rate(&self) -> f64 {
        self.inner.max_audit_rate()
    }

    #[getter]
    fn chow_threshold(&self) -> f64 {
        self.inner.chow_threshold()
    }

    fn decide(&self, posterior: f64, rng_seed: i128) -> PyResult<PyDecision> {
        let seed = check_u64_seed(rng_seed)?;
        let inner = self.inner.decide(posterior, seed).map_err(to_py_err)?;
        Ok(PyDecision { inner })
    }

    fn decide_batch(
        &self,
        py: Python<'_>,
        posteriors: Vec<f64>,
        rng_seeds: Vec<i128>,
    ) -> PyResult<Vec<PyDecision>> {
        let mut checked_seeds = Vec::with_capacity(rng_seeds.len());
        for s in rng_seeds {
            checked_seeds.push(check_u64_seed(s)?);
        }
        let inner_ref = &self.inner;
        let out = py
            .detach(|| inner_ref.decide_batch(&posteriors, &checked_seeds))
            .map_err(to_py_err)?;
        Ok(out.into_iter().map(|inner| PyDecision { inner }).collect())
    }

    fn decide_cascade(&self, posterior: f64) -> PyResult<PyCascadeDecision> {
        let inner = self.inner.decide_cascade(posterior).map_err(to_py_err)?;
        Ok(PyCascadeDecision { inner })
    }

    fn update_posterior(&self, posterior: f64, tier_id: &str, passed: bool) -> PyResult<f64> {
        self.inner
            .update_posterior(posterior, tier_id, passed)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (attacker_gain, catch_penalty, tier_id=None))]
    fn stackelberg_audit_rate(
        &self,
        attacker_gain: f64,
        catch_penalty: f64,
        tier_id: Option<&str>,
    ) -> PyResult<f64> {
        self.inner
            .stackelberg_audit_rate(attacker_gain, catch_penalty, tier_id)
            .map_err(to_py_err)
    }

    fn thresholds(&self) -> PyPolicyFrontier {
        PyPolicyFrontier {
            inner: self.inner.thresholds(),
        }
    }

    fn cascade_thresholds(&self) -> PyPolicyFrontier {
        PyPolicyFrontier {
            inner: self.inner.cascade_thresholds(),
        }
    }

    fn expected_tier_rates(&self, posteriors: Vec<f64>) -> PyResult<BTreeMap<String, f64>> {
        self.inner
            .expected_tier_rates(&posteriors)
            .map_err(to_py_err)
    }

    fn with_capacity_shadow_prices(
        &self,
        py: Python<'_>,
        posteriors: Vec<f64>,
        max_tier_rates: BTreeMap<String, f64>,
    ) -> PyResult<(Self, BTreeMap<String, f64>)> {
        let inner_ref = &self.inner;
        let (pol, mus) = py
            .detach(|| inner_ref.with_capacity_shadow_prices(&posteriors, &max_tier_rates))
            .map_err(to_py_err)?;
        Ok((Self { inner: pol }, mus))
    }

    #[pyo3(signature = (posteriors, outcomes, seeds, static_cutoff=0.85, environment_tiers=None))]
    fn evaluate_frontier(
        &self,
        py: Python<'_>,
        posteriors: Vec<f64>,
        outcomes: Vec<i64>,
        seeds: Vec<i128>,
        static_cutoff: f64,
        environment_tiers: Option<Vec<PyVerificationTier>>,
    ) -> PyResult<PyFrontierReport> {
        let mut checked_outcomes = Vec::with_capacity(outcomes.len());
        for (idx, val) in outcomes.into_iter().enumerate() {
            match val {
                0 => checked_outcomes.push(0_u8),
                1 => checked_outcomes.push(1_u8),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "invalid outcome at index {idx}: {val} (must be 0 or 1)"
                    )));
                }
            }
        }
        let mut checked_seeds = Vec::with_capacity(seeds.len());
        for s in seeds {
            checked_seeds.push(check_u64_seed(s)?);
        }
        let env_core: Option<Vec<CoreVerificationTier>> =
            environment_tiers.map(|ts| ts.into_iter().map(|t| t.inner).collect());
        let inner_ref = &self.inner;
        let inner = py
            .detach(|| match env_core.as_deref() {
                Some(env_slice) => inner_ref.evaluate_frontier_in_environment(
                    env_slice,
                    &posteriors,
                    &checked_outcomes,
                    &checked_seeds,
                    static_cutoff,
                ),
                None => inner_ref.evaluate_frontier_with_cutoff(
                    &posteriors,
                    &checked_outcomes,
                    &checked_seeds,
                    static_cutoff,
                ),
            })
            .map_err(to_py_err)?;
        Ok(PyFrontierReport { inner })
    }

    #[pyo3(signature = (environment_tiers, posteriors, outcomes, seeds, static_cutoff=0.85))]
    fn evaluate_frontier_in_environment(
        &self,
        py: Python<'_>,
        environment_tiers: Vec<PyVerificationTier>,
        posteriors: Vec<f64>,
        outcomes: Vec<i64>,
        seeds: Vec<i128>,
        static_cutoff: f64,
    ) -> PyResult<PyFrontierReport> {
        self.evaluate_frontier(
            py,
            posteriors,
            outcomes,
            seeds,
            static_cutoff,
            Some(environment_tiers),
        )
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreLadderPolicy::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

/// Online Beta-Binomial calibrator for inspection tier error rates.
#[pyclass(name = "TierCalibrator", module = "chow", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyTierCalibrator {
    inner: CoreTierCalibrator,
}

#[pymethods]
impl PyTierCalibrator {
    #[new]
    #[pyo3(signature = (credibility=0.95, prior_alpha=1.0, prior_beta=1.0))]
    fn new(credibility: f64, prior_alpha: f64, prior_beta: f64) -> PyResult<Self> {
        let inner = CoreTierCalibrator::with_prior(credibility, prior_alpha, prior_beta)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn credibility(&self) -> f64 {
        self.inner.credibility()
    }

    fn register(&mut self, tier_id: String) {
        self.inner.register(tier_id);
    }

    fn record_outcome(&mut self, tier_id: &str, tier_passed: bool, truth_bad: bool) {
        self.inner.record_outcome(tier_id, tier_passed, truth_bad);
    }

    fn observations(&self, tier_id: &str) -> Option<(u64, u64, u64, u64)> {
        self.inner.observations(tier_id)
    }

    fn fn_rate_upper(&self, tier_id: &str) -> Option<f64> {
        self.inner.fn_rate_upper(tier_id)
    }

    fn fp_rate_upper(&self, tier_id: &str) -> Option<f64> {
        self.inner.fp_rate_upper(tier_id)
    }

    fn fn_rate_mean(&self, tier_id: &str) -> Option<f64> {
        self.inner.fn_rate_mean(tier_id)
    }

    fn fp_rate_mean(&self, tier_id: &str) -> Option<f64> {
        self.inner.fp_rate_mean(tier_id)
    }

    fn calibrated_rates(&self) -> BTreeMap<String, (f64, f64)> {
        self.inner.calibrated_rates()
    }

    fn apply_to(&self, policy: &PyLadderPolicy) -> PyResult<PyLadderPolicy> {
        let inner = self.inner.apply_to(&policy.inner).map_err(to_py_err)?;
        Ok(PyLadderPolicy { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(bytes: Vec<u8>) -> PyResult<Self> {
        let inner = CoreTierCalibrator::from_bytes(&bytes).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("TierCalibrator(credibility={})", self.inner.credibility())
    }
}

/// Warm-started reviewer-capacity surcharge solver across rolling posterior batches.
#[pyclass(name = "CapacitySolver", module = "chow", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyCapacitySolver {
    inner: CoreCapacitySolver,
}

#[pymethods]
impl PyCapacitySolver {
    #[new]
    fn new(base: &PyLadderPolicy, max_tier_rates: BTreeMap<String, f64>) -> PyResult<Self> {
        let inner = CoreCapacitySolver::new(&base.inner, &max_tier_rates).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn evaluations(&self) -> u64 {
        self.inner.evaluations()
    }

    fn surcharges(&self) -> BTreeMap<String, f64> {
        self.inner.surcharges()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn solve(
        &mut self,
        py: Python<'_>,
        posteriors: Vec<f64>,
    ) -> PyResult<(PyLadderPolicy, BTreeMap<String, f64>)> {
        let inner_ref = &mut self.inner;
        let (pol, mus) = py
            .detach(|| inner_ref.solve(&posteriors))
            .map_err(to_py_err)?;
        Ok((PyLadderPolicy { inner: pol }, mus))
    }

    fn __repr__(&self) -> String {
        format!("CapacitySolver(evaluations={})", self.inner.evaluations())
    }
}

#[pymodule]
fn _chow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVerificationTier>()?;
    m.add_class::<PyDecision>()?;
    m.add_class::<PyCascadeDecision>()?;
    m.add_class::<PyRegimeInterval>()?;
    m.add_class::<PyPolicyFrontier>()?;
    m.add_class::<PyFrontierReport>()?;
    m.add_class::<PyLadderPolicy>()?;
    m.add_class::<PyTierCalibrator>()?;
    m.add_class::<PyCapacitySolver>()?;
    Ok(())
}
