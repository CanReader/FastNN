//! Softmax — activation layer.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// Softmax over the last dimension.
#[pyclass]
#[derive(Clone, Copy, Default)]
pub struct Softmax;

#[pymethods]
impl Softmax {
    #[new]
    pub fn new() -> Self {
        Self
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.softmax(),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for Softmax.
    pub fn train(&self) {}

    /// No-op for Softmax.
    pub fn eval(&self) {}

    /// No-op for Softmax (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "Softmax()".to_string()
    }
}
