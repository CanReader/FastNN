//! Linear — fully connected layer.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::{Tensor, parse_device};
use ::fastnn::nn::{Linear as RustLinear, Module};

/// Fully connected layer: `y = x · Wᵀ + b` over the last dimension.
#[pyclass]
pub struct Linear {
    pub(crate) inner: RustLinear,
}

#[pymethods]
impl Linear {
    #[new]
    pub fn new(in_features: usize, out_features: usize) -> Self {
        Self {
            inner: RustLinear::new(in_features, out_features),
        }
    }

    /// Forward pass.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        let in_features = self.inner.in_features();
        if x.inner.shape().last() != Some(&in_features) {
            return Err(PyValueError::new_err(format!(
                "Linear expects {in_features} input features, got shape {:?}",
                x.inner.shape()
            )));
        }
        let (input, layer) = (x.inner.device(), self.inner.weight.device());
        if input != layer {
            return Err(PyValueError::new_err(format!(
                "Linear: the input is on {input} but the layer is on {layer}"
            )));
        }
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    /// Learnable parameters (weight, bias).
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

    pub fn in_features(&self) -> usize {
        self.inner.in_features()
    }

    pub fn out_features(&self) -> usize {
        self.inner.out_features()
    }

    /// Move all parameters (weight, bias) to `device` ("cpu" or "cuda:{i}").
    ///
    /// Returns an error if CUDA is requested but unavailable.
    pub fn to(&self, device: &str) -> PyResult<()> {
        let dev = parse_device(device)?;
        self.inner.to_device(dev);
        Ok(())
    }

    /// No-op for Linear (no dropout/batchnorm state).
    pub fn train(&self) {}

    /// No-op for Linear (no dropout/batchnorm state).
    pub fn eval(&self) {}

    fn __repr__(&self) -> String {
        format!(
            "Linear(in_features={}, out_features={})",
            self.inner.in_features(),
            self.inner.out_features()
        )
    }
}
