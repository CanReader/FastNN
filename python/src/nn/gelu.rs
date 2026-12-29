//! GELU — activation layer.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// Exact GELU activation.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct GELU;

#[pymethods]
impl GELU {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.gelu(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for GELU.
    pub fn train(&self) {}

    /// No-op for GELU.
    pub fn eval(&self) {}

    /// No-op for GELU (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "GELU()".to_string()
    }
}
