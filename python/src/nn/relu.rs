//! ReLU — activation layer.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;

/// ReLU activation: `max(0, x)`.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct ReLU;

#[pymethods]
impl ReLU {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.relu(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<Py<Param>> {
        Vec::new()
    }

    /// No-op for ReLU.
    pub fn train(&self) {}

    /// No-op for ReLU.
    pub fn eval(&self) {}

    /// No-op for ReLU (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "ReLU()".to_string()
    }
}
