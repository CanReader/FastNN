//! Ema — exponential moving average of the weights.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::Ema as RustEma;

/// Shadow weights: `shadow = decay * shadow + (1 - decay) * param` after every step.
#[pyclass]
pub struct Ema {
    pub(crate) inner: RustEma,
}

#[pymethods]
impl Ema {
    #[new]
    pub fn new(py: Python, params: Vec<Py<Param>>, decay: f32) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let inner = RustEma::new(inner_params, decay);
        Ok(Self { inner })
    }

    /// Fold the current weights into the average. Call after `opt.step()`.
    pub fn update(&mut self) {
        self.inner.update();
    }

    /// Swap the current weights with the shadow weights. Call again to swap back.
    pub fn swap(&mut self) {
        self.inner.swap();
    }

    fn __repr__(&self) -> String {
        "Ema".to_string()
    }
}
