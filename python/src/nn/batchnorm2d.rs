//! BatchNorm2d — normalize each channel over batch and spatial dims.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{BatchNorm2d as RustBatchNorm2d, Module};

/// Normalize each channel of `[N, C, H, W]` over batch and spatial positions.
#[pyclass]
pub struct BatchNorm2d {
    pub(crate) inner: RustBatchNorm2d,
}

#[pymethods]
impl BatchNorm2d {
    #[new]
    pub fn new(channels: usize) -> Self {
        Self {
            inner: RustBatchNorm2d::new(channels),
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

    /// Restore one persistent running statistic from a checkpoint.
    pub fn set_named_buffer(&self, name: &str, value: &Tensor) -> PyResult<()> {
        let buffer = match name {
            "running_mean" => &self.inner.running_mean,
            "running_var" => &self.inner.running_var,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown BatchNorm2d buffer '{name}'"
                )));
            }
        };
        if buffer.value().shape() != value.inner.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "BatchNorm2d buffer '{name}' shape mismatch"
            )));
        }
        buffer.set_value(value.inner.clone().to(buffer.value().device()));
        Ok(())
    }

    /// Persistent running statistics used by evaluation and checkpoints.
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.inner
            .named_buffers()
            .into_iter()
            .map(|(name, buffer)| {
                (
                    name,
                    Tensor {
                        inner: buffer.value(),
                    },
                )
            })
            .collect()
    }

    pub fn train(&self) {
        self.inner.train();
    }

    pub fn eval(&self) {
        self.inner.eval();
    }

    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        self.inner.to_device(dev);
        Ok(())
    }

    fn __repr__(&self) -> String {
        "BatchNorm2d".to_string()
    }
}
