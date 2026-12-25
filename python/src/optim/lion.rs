//! Lion — updates by the sign of an interpolated momentum.

use pyo3::prelude::*;

use crate::param::Param;
use ::fastnn::nn::param::Param as RustParam;
use ::fastnn::optim::{Lion as RustLion, Optimizer};

/// Lion (Chen et al., 2023): every coordinate moves by exactly `lr`.
#[pyclass]
pub struct Lion {
    pub(crate) inner: RustLion,
}

#[pymethods]
impl Lion {
    #[new]
    pub fn new(py: Python, params: Vec<Py<Param>>, lr: f32) -> PyResult<Self> {
        let inner_params: Vec<RustParam> = params
            .into_iter()
            .map(|p| {
                let py_param = p.borrow(py);
                py_param.inner.clone()
            })
            .collect();
        let opt = RustLion::new(inner_params, lr);
        Ok(Self { inner: opt })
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
            "Lion(lr={}, params={})",
            self.inner.lr(),
            self.inner.parameters().len()
        )
    }
}
