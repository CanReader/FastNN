//! Sigmoid — activation layer.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// Sigmoid activation: `1 / (1 + e^-x)`.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct Sigmoid;

#[pymethods]
impl Sigmoid {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.sigmoid(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for Sigmoid.
    pub fn train(&self) {}

    /// No-op for Sigmoid.
    pub fn eval(&self) {}

    /// No-op for Sigmoid (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "Sigmoid()".to_string()
    }
}
