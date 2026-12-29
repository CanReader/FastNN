//! Adagrad and Adadelta.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{Adadelta as RustAdadelta, Adagrad as RustAdagrad, Optimizer};

/// Adagrad. Steps shrink as squared gradients accumulate.
#[pyclass]
pub struct Adagrad {
    pub(crate) inner: RustAdagrad,
    #[allow(dead_code)] // Used by the checkpoint IO bindings in the follow-up commit.
    pub(crate) config: Vec<f32>,
}

#[pymethods]
impl Adagrad {
    #[new]
    pub fn new(py: Python, params: Vec<Py<Param>>, lr: f32, eps: f32) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let opt = RustAdagrad::new(inner_params, lr).eps(eps);
        Ok(Self {
            inner: opt,
            config: vec![eps],
        })
    }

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

    pub fn step(&mut self) {
        self.inner.step();
    }

    pub fn lr(&self) -> f32 {
        self.inner.lr()
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    fn __repr__(&self) -> String {
        format!(
            "Adagrad(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}

/// Adadelta: Adagrad with an exponential window. `lr` defaults to 1.0.
#[pyclass]
pub struct Adadelta {
    pub(crate) inner: RustAdadelta,
    #[allow(dead_code)] // Used by the checkpoint IO bindings in the follow-up commit.
    pub(crate) config: Vec<f32>,
}

#[pymethods]
impl Adadelta {
    #[new]
    pub fn new(py: Python, params: Vec<Py<Param>>, lr: f32, rho: f32, eps: f32) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let mut opt = RustAdadelta::new(inner_params).rho(rho).eps(eps);
        opt.set_lr(lr);
        Ok(Self {
            inner: opt,
            config: vec![rho, eps],
        })
    }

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

    pub fn step(&mut self) {
        self.inner.step();
    }

    pub fn lr(&self) -> f32 {
        self.inner.lr()
    }

    pub fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    fn __repr__(&self) -> String {
        format!(
            "Adadelta(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
