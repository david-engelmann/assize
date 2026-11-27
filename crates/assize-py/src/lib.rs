use assize::{
    AssizeError, Decision as CoreDecision, FrontierReport as CoreFrontierReport,
    LadderPolicy as CoreLadderPolicy, PolicyFrontier as CorePolicyFrontier,
    RegimeInterval as CoreRegimeInterval, VerificationTier as CoreVerificationTier,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_py_err(err: AssizeError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn check_u64_seed(seed: i128) -> PyResult<u64> {
    u64::try_from(seed)
        .map_err(|_| PyValueError::new_err(format!("rng_seed out of u64 range: {seed}")))
}

#[pyclass(name = "VerificationTier", module = "assize", frozen)]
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

#[pyclass(name = "Decision", module = "assize", frozen)]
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

#[pyclass(name = "RegimeInterval", module = "assize", frozen)]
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

#[pyclass(name = "PolicyFrontier", module = "assize", frozen)]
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

#[pyclass(name = "FrontierReport", module = "assize", frozen)]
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

#[pyclass(name = "LadderPolicy", module = "assize", frozen)]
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

    fn thresholds(&self) -> PyPolicyFrontier {
        PyPolicyFrontier {
            inner: self.inner.thresholds(),
        }
    }

    #[pyo3(signature = (posteriors, outcomes, seeds, static_cutoff=0.85))]
    fn evaluate_frontier(
        &self,
        posteriors: Vec<f64>,
        outcomes: Vec<i64>,
        seeds: Vec<i128>,
        static_cutoff: f64,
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
        let inner = self
            .inner
            .evaluate_frontier_with_cutoff(
                &posteriors,
                &checked_outcomes,
                &checked_seeds,
                static_cutoff,
            )
            .map_err(to_py_err)?;
        Ok(PyFrontierReport { inner })
    }
}

#[pymodule]
fn _assize(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVerificationTier>()?;
    m.add_class::<PyDecision>()?;
    m.add_class::<PyRegimeInterval>()?;
    m.add_class::<PyPolicyFrontier>()?;
    m.add_class::<PyFrontierReport>()?;
    m.add_class::<PyLadderPolicy>()?;
    Ok(())
}
