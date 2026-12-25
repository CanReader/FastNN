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

    pub fn train(&self) {}

    pub fn eval(&self) {}

    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        for (_, p) in self.inner.named_parameters() {
            p.set_value(p.value().to(dev));
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        "BatchNorm2d".to_string()
    }
}
