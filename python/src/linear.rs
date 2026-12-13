//! Linear — fully connected layer.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Linear as RustLinear, Module};

/// Fully connected layer: `y = x · Wᵀ + b` over the last dimension.
#[pyclass]
pub struct Linear {
    pub(crate) inner: RustLinear,
}

#[pymethods]
impl Linear {
    #[new]
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            inner: RustLinear::new(in_features, out_features),
        }
    }

    /// Forward pass.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: self.inner.forward(&x.inner),
        }
    }

    /// Learnable parameters (weight, bias).
    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(_, p)| Py::new(py, Param { inner: p }))
            .collect()
    }

    pub fn in_features(&self) -> usize {
        self.inner.in_features()
    }

    pub fn out_features(&self) -> usize {
        self.inner.out_features()
    }

    /// No-op for Linear (no dropout/batchnorm state).
    pub fn train(&self) {}

    /// No-op for Linear (no dropout/batchnorm state).
    pub fn eval(&self) {}

    fn __repr__(&self) -> String {
        format!(
            "Linear(in_features={}, out_features={})",
            self.inner.in_features(),
            self.inner.out_features()
        )
    }
}
