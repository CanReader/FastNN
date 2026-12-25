//! Reshape — change to a fixed shape, `-1` infers one dimension.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{Reshape as RustReshape, Module};

/// Reshape to a fixed shape.
#[pyclass]
pub struct Reshape {
    pub(crate) inner: RustReshape,
}

#[pymethods]
impl Reshape {
    #[new]
    pub fn new(dims: Vec<i64>) -> Self {
        Self {
            inner: RustReshape::new(&dims),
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
        "Reshape".to_string()
    }
}
