//! AdamW — Adam with decoupled weight decay.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{AdamW as RustAdamW, Optimizer};

/// AdamW with decoupled weight decay.
#[pyclass]
pub struct AdamW {
    pub(crate) inner: RustAdamW,
    #[allow(dead_code)] // Used by the checkpoint IO bindings in the follow-up commit.
    pub(crate) config: Vec<f32>,
}

#[pymethods]
impl AdamW {
    #[new]
    pub fn new(
        py: Python,
        params: Vec<Py<Param>>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let opt = RustAdamW::new(inner_params, lr)
            .betas(beta1, beta2)
            .eps(eps)
            .weight_decay(weight_decay);
        Ok(Self {
            inner: opt,
            config: vec![beta1, beta2, eps, weight_decay],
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
            "AdamW(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
