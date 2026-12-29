//! Lookahead — slow-weight averaging around any inner optimizer.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::tensor::Tensor as RustTensor;

/// Lookahead (Zhang et al., 2019): every `k` inner steps, move slow weights
/// `alpha` of the way toward the fast weights.
#[pyclass]
pub struct Lookahead {
    pub(crate) inner: Py<pyo3::PyAny>,
    pub(crate) slow: Vec<RustTensor>,
    pub(crate) k: usize,
    pub(crate) alpha: f32,
    pub(crate) since_sync: usize,
}

#[pymethods]
impl Lookahead {
    #[new]
    pub fn new(py: Python, inner: Py<pyo3::PyAny>, k: usize, alpha: f32) -> PyResult<Self> {
        if k == 0 {
            return Err(PyValueError::new_err("lookahead needs k >= 1"));
        }
        if !(0.0..=1.0).contains(&alpha) {
            return Err(PyValueError::new_err(format!(
                "alpha must be in [0, 1], got {alpha}"
            )));
        }

        // Seed slow weights from the inner optimizer's current parameter values.
        let inner_bound = inner.bind(py);
        let params: Vec<Py<Param>> = inner_bound.call_method0("parameters")?.extract()?;
        let mut slow = Vec::new();
        for p in params {
            let py_param = p.borrow(py);
            slow.push(py_param.inner.value());
        }

        Ok(Self {
            inner,
            slow,
            k,
            alpha,
            since_sync: 0,
        })
    }

    /// Parameters managed by the wrapped optimizer.
    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        self.inner.bind(py).call_method0("parameters")?.extract()
    }

    /// Apply one inner step, then sync slow weights every `k` steps.
    pub fn step(&mut self, py: Python) -> PyResult<()> {
        self.inner.bind(py).call_method0("step")?;
        self.since_sync += 1;
        if self.since_sync < self.k {
            return Ok(());
        }
        self.since_sync = 0;

        let inner_bound = self.inner.bind(py);
        let params: Vec<Py<Param>> = inner_bound.call_method0("parameters")?.extract()?;
        for (index, p) in params.iter().enumerate() {
            let py_param = p.borrow(py);
            let fast: RustTensor = py_param.inner.value();
            let slow_val = self.slow[index].clone();
            // slow <- slow + alpha * (fast - slow)  (Zhang et al., 2019)
            let interpolated = slow_val.add(&fast.sub(&slow_val).mul_scalar(self.alpha));
            self.slow[index] = interpolated.clone();
            py_param.inner.set_value(interpolated);
        }
        Ok(())
    }

    /// Discard all accumulated gradients.
    pub fn zero_grad(&self, py: Python) -> PyResult<()> {
        self.inner.bind(py).call_method0("zero_grad")?;
        Ok(())
    }

    /// Current learning rate.
    pub fn lr(&self, py: Python) -> PyResult<f32> {
        self.inner.bind(py).call_method0("lr")?.extract()
    }

    /// Set the learning rate.
    pub fn set_lr(&self, py: Python, lr: f32) -> PyResult<()> {
        self.inner.bind(py).call_method1("set_lr", (lr,))?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("Lookahead(k={}, alpha={})", self.k, self.alpha)
    }
}
