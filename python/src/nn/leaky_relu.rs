//! LeakyReLU — activation layer with configurable negative slope.

use pyo3::prelude::*;

use crate::tensor::Tensor;

/// ReLU with a small slope for negative inputs.
#[pyclass]
pub struct LeakyReLU {
    slope: f32,
}

#[pymethods]
impl LeakyReLU {
    #[new]
    pub fn new(slope: f32) -> Self {
        Self { slope }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        Tensor {
            inner: x.inner.leaky_relu(self.slope),
        }
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for LeakyReLU.
    pub fn train(&self) {}

    /// No-op for LeakyReLU.
    pub fn eval(&self) {}

    /// No-op for LeakyReLU (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("LeakyReLU(slope={})", self.slope)
    }
}
