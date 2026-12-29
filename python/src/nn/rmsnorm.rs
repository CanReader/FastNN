//! RMSNorm — scale by RMS of each sample, no mean subtraction.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, RMSNorm as RustRMSNorm};

/// Scale by the root-mean-square of each sample, with no mean subtraction.
#[pyclass]
pub struct RMSNorm {
    pub(crate) inner: RustRMSNorm,
}

#[pymethods]
impl RMSNorm {
    #[new]
    pub fn new(size: usize) -> Self {
        Self {
            inner: RustRMSNorm::new(size),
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
        "RMSNorm".to_string()
    }
}
