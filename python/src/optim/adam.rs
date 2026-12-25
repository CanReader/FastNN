//! Adam — Adam optimizer.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{Adam as RustAdam, Optimizer};

/// Adam optimizer with adaptive learning rates.
#[pyclass]
pub struct Adam {
    pub(crate) inner: RustAdam,
}

#[pymethods]
impl Adam {
    #[new]
    pub fn new(py: Python, params: Vec<Py<Param>>, lr: f32) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        Ok(Self {
            inner: RustAdam::new(inner_params, lr),
        })
    }

    /// Discard all accumulated gradients.
    pub fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    /// Learnable parameters held by this optimizer.
    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        self.inner
            .parameters()
            .iter()
            .cloned()
            .map(|p| Py::new(py, Param { inner: p }))
            .collect()
    }

    /// Apply one update from the gradients currently in each parameter.
    pub fn step(&mut self) {
        self.inner.step();
    }

    /// Current learning rate.
    pub fn lr(&self) -> f32 {
        self.inner.lr()
    }

    /// Set the learning rate.
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    fn __repr__(&self) -> String {
        format!(
            "Adam(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
