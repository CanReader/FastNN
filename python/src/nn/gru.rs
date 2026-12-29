//! GRU — single-layer unidirectional GRU.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{GRU as RustGRU, Module};

fn validate_sequence_input(x: &Tensor, input_size: usize, layer: &str) -> PyResult<()> {
    let shape = x.inner.shape();
    if shape.len() != 3 || shape[2] != input_size || shape[1] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{layer} expects [batch, sequence, {input_size}], got {shape:?}"
        )));
    }
    Ok(())
}

/// Single-layer unidirectional GRU over `[batch, sequence, input_size]`.
#[pyclass]
pub struct GRU {
    pub(crate) inner: RustGRU,
    input_size: usize,
    hidden_size: usize,
}

#[pymethods]
impl GRU {
    #[new]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            inner: RustGRU::new(input_size, hidden_size),
            input_size,
            hidden_size,
        }
    }

    /// Run over `[batch, sequence, input_size]`, returning `(output, h)`.
    /// `initial_h` is an optional `[batch, hidden_size]`.
    #[pyo3(signature = (x, initial_h=None))]
    pub fn run(&self, x: &Tensor, initial_h: Option<&Tensor>) -> PyResult<(Tensor, Tensor)> {
        validate_sequence_input(x, self.input_size, "GRU")?;
        let input_shape = x.inner.shape();
        if let Some(state) = initial_h {
            let expected_state_shape = [input_shape[0], self.hidden_size];
            if state.inner.shape() != expected_state_shape.as_slice() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "GRU initial_h must have shape {expected_state_shape:?}, got {:?}",
                    state.inner.shape()
                )));
            }
            if state.inner.device().to_string() != x.inner.device().to_string() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "GRU initial_h must be on the same device as input",
                ));
            }
        }
        let initial = initial_h.map(|h| &h.inner);
        let (out, h) = self.inner.run(&x.inner, initial);
        Ok((Tensor { inner: out }, Tensor { inner: h }))
    }

    /// Forward: returns only the output tensor.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        validate_sequence_input(x, self.input_size, "GRU")?;
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    /// Learnable parameters.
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

    /// Training mode.
    pub fn train(&self) {
        self.inner.train();
    }

    /// Inference mode.
    pub fn eval(&self) {
        self.inner.eval();
    }

    /// Move all parameters to `device` ("cpu" or "cuda:{i}").
    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        self.inner.to_device(dev);
        Ok(())
    }

    fn __repr__(&self) -> String {
        "GRU".to_string()
    }
}
