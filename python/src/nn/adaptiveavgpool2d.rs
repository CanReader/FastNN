//! AdaptiveAvgPool2d — average into a fixed output size.

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::{AdaptiveAvgPool2d as RustAdaptiveAvgPool2d, Module};

/// Average into a fixed output size, whatever the input resolution.
#[pyclass]
pub struct AdaptiveAvgPool2d {
    pub(crate) inner: RustAdaptiveAvgPool2d,
}

#[pymethods]
impl AdaptiveAvgPool2d {
    #[new]
    pub fn new(output_h: usize, output_w: usize) -> Self {
        Self {
            inner: RustAdaptiveAvgPool2d::new((output_h, output_w)),
        }
    }

    /// Collapse each channel to a single number.
    #[staticmethod]
    pub fn global() -> Self {
        Self {
            inner: RustAdaptiveAvgPool2d::global(),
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
        "AdaptiveAvgPool2d".to_string()
    }
}
