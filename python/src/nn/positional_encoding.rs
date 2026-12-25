//! PositionalEncoding — fixed sinusoidal position signal.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{PositionalEncoding as RustPositionalEncoding, Module};

/// Fixed sinusoidal position signal, added to token embeddings.
#[pyclass]
pub struct PositionalEncoding {
    pub(crate) inner: RustPositionalEncoding,
}

#[pymethods]
impl PositionalEncoding {
    #[new]
    pub fn new(dim: usize, max_len: usize) -> Self {
        Self {
            inner: RustPositionalEncoding::new(dim, max_len),
        }
    }

    /// Add positions to a `[batch, sequence, dim]` input.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    pub fn parameters(&self, _py: Python) -> Vec<pyo3::Py<pyo3::PyAny>> {
        Vec::new()
    }

    /// No-op for PositionalEncoding.
    pub fn train(&self) {}

    /// No-op for PositionalEncoding.
    pub fn eval(&self) {}

    /// No-op for PositionalEncoding (no parameters to move).
    pub fn to(&self, _device: &str) -> PyResult<()> {
        Ok(())
    }

    fn __repr__(&self) -> String {
        "PositionalEncoding".to_string()
    }
}
