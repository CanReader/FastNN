//! ConvTranspose1d — transposed 1-D convolution over [N, C, L].

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{ConvTranspose1d as RustConvTranspose1d, Module};

/// Transposed 1-D convolution over `[N, C, L]`.
#[pyclass]
pub struct ConvTranspose1d {
    pub(crate) inner: RustConvTranspose1d,
}

#[pymethods]
impl ConvTranspose1d {
    #[new]
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self {
            inner: RustConvTranspose1d::new(in_channels, out_channels, kernel, stride, padding),
        }
    }

    /// Forward pass.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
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

    /// Training mode (no-op for ConvTranspose1d).
    pub fn train(&self) {}

    /// Inference mode (no-op for ConvTranspose1d).
    pub fn eval(&self) {}

    /// Move all parameters to `device` ("cpu" or "cuda:{i}").
    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        for (_, p) in self.inner.named_parameters() {
            p.set_value(p.value().to(dev));
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        "ConvTranspose1d".to_string()
    }
}
