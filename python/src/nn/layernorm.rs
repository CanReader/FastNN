//! LayerNorm — normalize over the last dimension.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{LayerNorm as RustLayerNorm, Module};

/// Normalize each sample over its last dimension, then scale and shift.
#[pyclass]
pub struct LayerNorm {
    pub(crate) inner: RustLayerNorm,
}

#[pymethods]
impl LayerNorm {
    #[new]
    pub fn new(size: usize) -> Self {
        Self {
            inner: RustLayerNorm::new(size),
        }
    }

    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(_, p)| Py::new(py, Param { inner: p }))
            .collect()
    }

    /// Named learnable parameters, preserving the Rust layer's parameter names.
    pub fn named_parameters(&self, py: Python) -> PyResult<Vec<(String, Py<Param>)>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(name, p)| Ok((name, Py::new(py, Param { inner: p })?)))
            .collect()
    }

    pub fn train(&self) {}

    pub fn eval(&self) {}

    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        self.inner.to_device(dev);
        Ok(())
    }

    fn __repr__(&self) -> String {
        "LayerNorm".to_string()
    }
}
