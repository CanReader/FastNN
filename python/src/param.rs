//! Param — shared handle to a learnable tensor (+ gradient).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::{parse_device, Tensor};
use ::fastnn::nn::param::Param as RustParam;

/// Shared handle to a learnable tensor plus its gradient.
#[pyclass]
#[derive(Clone)]
pub struct Param {
    pub(crate) inner: RustParam,
}

#[pymethods]
impl Param {
    /// The current value, detached from the graph.
    pub fn value(&self) -> Tensor {
        Tensor {
            inner: self.inner.value(),
        }
    }

    /// Replace the value for every handle. Shape must not change.
    pub fn set_value(&self, tensor: &Tensor) -> PyResult<()> {
        if self.inner.shape() != tensor.inner.shape() {
            return Err(PyValueError::new_err(format!(
                "Param::set_value: shape must stay {:?}, got {:?}",
                self.inner.shape(),
                tensor.inner.shape()
            )));
        }
        self.inner.set_value(tensor.inner.clone());
        Ok(())
    }

    /// Shape of the parameter.
    pub fn shape(&self) -> Vec<usize> {
        self.inner.shape()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.inner.numel()
    }

    /// The accumulated gradient, if backward() has reached this parameter.
    pub fn grad(&self) -> Option<Tensor> {
        self.inner.grad().map(|g| Tensor { inner: g })
    }

    /// Discard the accumulated gradient.
    pub fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    /// Stop training this parameter.
    pub fn freeze(&self) {
        self.inner.freeze();
    }

    /// Undo freeze().
    pub fn unfreeze(&self) {
        self.inner.unfreeze();
    }

    /// Whether optimizers should update this parameter.
    pub fn is_trainable(&self) -> bool {
        self.inner.is_trainable()
    }

    /// Move this parameter's value to `device` ("cpu" or "cuda:{i}").
    ///
    /// Returns an error if CUDA is requested but unavailable.
    pub fn to(&self, device: &str) -> PyResult<()> {
        let dev = parse_device(device)?;
        let val = self.inner.value();
        self.inner.set_value(val.to(dev));
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("Param(shape={:?})", self.inner.shape())
    }
}
