//! LSTM — single-layer unidirectional LSTM.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{LSTM as RustLSTM, Module};

fn validate_sequence_input(x: &Tensor, input_size: usize, layer: &str) -> PyResult<()> {
    let shape = x.inner.shape();
    if shape.len() != 3 || shape[2] != input_size || shape[1] == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{layer} expects [batch, sequence, {input_size}], got {shape:?}"
        )));
    }
    Ok(())
}

/// Single-layer unidirectional LSTM over `[batch, sequence, input_size]`.
#[pyclass]
pub struct LSTM {
    pub(crate) inner: RustLSTM,
    input_size: usize,
    hidden_size: usize,
}

#[pymethods]
impl LSTM {
    #[new]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            inner: RustLSTM::new(input_size, hidden_size),
            input_size,
            hidden_size,
        }
    }

    /// Run over `[batch, sequence, input_size]`, returning `(output, h, c)`.
    /// `initial_h` and `initial_c` are optional `[batch, hidden_size]`.
    #[pyo3(signature = (x, initial_h=None, initial_c=None))]
    pub fn run(
        &self,
        x: &Tensor,
        initial_h: Option<&Tensor>,
        initial_c: Option<&Tensor>,
    ) -> PyResult<(Tensor, Tensor, Tensor)> {
        validate_sequence_input(x, self.input_size, "LSTM")?;
        let input_shape = x.inner.shape();
        let expected_state_shape = [input_shape[0], self.hidden_size];
        for (name, state) in [("initial_h", initial_h), ("initial_c", initial_c)] {
            if let Some(state) = state {
                if state.inner.shape() != expected_state_shape.as_slice() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "LSTM {name} must have shape {expected_state_shape:?}, got {:?}",
                        state.inner.shape()
                    )));
                }
                if state.inner.device().to_string() != x.inner.device().to_string() {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "LSTM {name} must be on the same device as input"
                    )));
                }
            }
        }
        let zero_state =
            || ::fastnn::tensor::Tensor::zeros(&expected_state_shape).to(x.inner.device());
        let initial_h_zero = zero_state();
        let initial_c_zero = zero_state();
        let h = initial_h
            .map(|state| &state.inner)
            .unwrap_or(&initial_h_zero);
        let c = initial_c
            .map(|state| &state.inner)
            .unwrap_or(&initial_c_zero);
        let (out, h, c) = self.inner.run(&x.inner, Some((h, c)));
        Ok((
            Tensor { inner: out },
            Tensor { inner: h },
            Tensor { inner: c },
        ))
    }

    /// Forward: returns only the output tensor.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        validate_sequence_input(x, self.input_size, "LSTM")?;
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
        "LSTM".to_string()
    }
}
