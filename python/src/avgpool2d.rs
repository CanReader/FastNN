//! AvgPool2d — average over each `kernel × kernel` window.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{AvgPool2d as RustAvgPool2d, Module};

/// Average the values in each window.
#[pyclass]
pub struct AvgPool2d {
    pub(crate) inner: RustAvgPool2d,
}

#[pymethods]
impl AvgPool2d {
    #[new]
    pub fn new(kernel: usize) -> Self {
        Self {
            inner: RustAvgPool2d::new(kernel),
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
        "AvgPool2d".to_string()
    }
}
