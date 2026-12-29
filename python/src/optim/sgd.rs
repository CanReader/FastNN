//! SGD — stochastic gradient descent with optional momentum and weight decay.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{Optimizer, SGD as RustSGD};

/// SGD with optional momentum, Nesterov, and weight decay.
#[pyclass]
pub struct SGD {
    pub(crate) inner: RustSGD,
    #[allow(dead_code)] // Used by the checkpoint IO bindings in the follow-up commit.
    pub(crate) config: Vec<f32>,
}

#[pymethods]
impl SGD {
    #[new]
    pub fn new(
        py: Python,
        params: Vec<Py<Param>>,
        lr: f32,
        momentum: f32,
        dampening: f32,
        weight_decay: f32,
        nesterov: bool,
    ) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let mut opt = RustSGD::new(inner_params, lr);
        opt = opt
            .momentum(momentum)
            .dampening(dampening)
            .weight_decay(weight_decay);
        if nesterov {
            opt = opt.nesterov(true);
        }
        Ok(Self {
            inner: opt,
            config: vec![momentum, dampening, weight_decay, nesterov as u8 as f32],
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
            "SGD(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
