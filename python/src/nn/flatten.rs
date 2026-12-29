//! Flatten — collapse everything after the batch dimension.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{Flatten as RustFlatten, Module};

/// Flatten everything after dimension `from`.
#[pyclass]
pub struct Flatten {
    pub(crate) inner: RustFlatten,
}

impl Default for Flatten {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl Flatten {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: RustFlatten::new(),
        }
    }

    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    pub fn parameters(&self, _py: Python) -> PyResult<Vec<pyo3::Py<pyo3::PyAny>>> {
        Ok(Vec::new())
    }

    pub fn train(&self) {}

    pub fn eval(&self) {}

    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "Flatten".to_string()
    }
}
