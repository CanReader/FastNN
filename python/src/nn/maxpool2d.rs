//! MaxPool2d — max over each `kernel × kernel` window.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{MaxPool2d as RustMaxPool2d, Module};

/// Keep the largest value in each window.
#[pyclass]
pub struct MaxPool2d {
    pub(crate) inner: RustMaxPool2d,
}

#[pymethods]
impl MaxPool2d {
    #[new]
    pub fn new(kernel: usize) -> Self {
        Self {
            inner: RustMaxPool2d::new(kernel),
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
        "MaxPool2d".to_string()
    }
}
