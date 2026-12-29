//! RMSprop — divide each gradient by a running estimate of its own scale.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{Optimizer, RMSprop as RustRMSprop};

/// RMSprop, optionally centered and with classical momentum.
#[pyclass]
pub struct RMSprop {
    pub(crate) inner: RustRMSprop,
    #[allow(dead_code)] // Used by the checkpoint IO bindings in the follow-up commit.
    pub(crate) config: Vec<f32>,
}

#[pymethods]
impl RMSprop {
    #[new]
    pub fn new(
        py: Python,
        params: Vec<Py<Param>>,
        lr: f32,
        alpha: f32,
        eps: f32,
        momentum: f32,
        centered: bool,
    ) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let mut opt = RustRMSprop::new(inner_params, lr).alpha(alpha).eps(eps);
        if momentum > 0.0 {
            opt = opt.momentum(momentum);
        }
        if centered {
            opt = opt.centered();
        }
        Ok(Self {
            inner: opt,
            config: vec![alpha, eps, momentum, centered as u8 as f32],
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
            "RMSprop(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
