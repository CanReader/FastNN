//! SiLU (Swish) — activation layer.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// SiLU / swish activation: `x · sigmoid(x)`.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct SiLU;

#[pymethods]
impl SiLU {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.silu(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for SiLU.
    pub fn train(&self) {}

    /// No-op for SiLU.
    pub fn eval(&self) {}

    /// No-op for SiLU (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "SiLU()".to_string()
    }
}
