//! ConvTranspose2d — transposed 2-D convolution over [N, C, H, W].

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{ConvTranspose2d as RustConvTranspose2d, Module};

/// Transposed 2-D convolution over `[N, C, H, W]`.
#[pyclass]
pub struct ConvTranspose2d {
    pub(crate) inner: RustConvTranspose2d,
}

#[pymethods]
impl ConvTranspose2d {
    #[new]
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
    ) -> Self {
        Self {
            inner: RustConvTranspose2d::new(in_channels, out_channels, kernel, stride, padding),
        }
    }

    /// Output spatial size for an input of `(height, width)`.
    pub fn output_size(&self, height: usize, width: usize) -> (usize, usize) {
        self.inner.output_size(height, width)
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

    /// Named learnable parameters, preserving the Rust layer's parameter names.
    pub fn named_parameters(&self, py: Python) -> PyResult<Vec<(String, Py<Param>)>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(name, p)| Ok((name, Py::new(py, Param { inner: p })?)))
            .collect()
    }

    /// Training mode (no-op for ConvTranspose2d).
    pub fn train(&self) {}

    /// Inference mode (no-op for ConvTranspose2d).
    pub fn eval(&self) {}

    /// Move all parameters to `device` ("cpu" or "cuda:{i}").
    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        self.inner.to_device(dev);
        Ok(())
    }

    fn __repr__(&self) -> String {
        "ConvTranspose2d".to_string()
    }
}
