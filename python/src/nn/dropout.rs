//! Dropout — zero each element with probability `p` while training.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{Dropout as RustDropout, Module};

/// Zero each element with probability `p` while training.
#[pyclass]
pub struct Dropout {
    pub(crate) inner: RustDropout,
}

#[pymethods]
impl Dropout {
    #[new]
    pub fn new(p: f32) -> PyResult<Self> {
        if !(0.0..1.0).contains(&p) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dropout probability must be in [0, 1), got {p}"
            )));
        }
        Ok(Self {
            inner: RustDropout::new(p),
        })
    }

    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    pub fn parameters(&self, _py: Python) -> PyResult<Vec<pyo3::Py<pyo3::PyAny>>> {
        Ok(Vec::new())
    }

    pub fn train(&self) {
        self.inner.train();
    }

    pub fn eval(&self) {
        self.inner.eval();
    }

    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "Dropout".to_string()
    }
}
