//! Tanh — activation layer.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// Hyperbolic tangent activation.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct Tanh;

#[pymethods]
impl Tanh {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.tanh(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for Tanh.
    pub fn train(&self) {}

    /// No-op for Tanh.
    pub fn eval(&self) {}

    /// No-op for Tanh (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "Tanh()".to_string()
    }
}
