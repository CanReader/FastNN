//! GRU — single-layer unidirectional GRU.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{GRU as RustGRU, Module};

/// Single-layer unidirectional GRU over `[batch, sequence, input_size]`.
#[pyclass]
pub struct GRU {
    pub(crate) inner: RustGRU,
}

#[pymethods]
impl GRU {
    #[new]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            inner: RustGRU::new(input_size, hidden_size),
        }
    }

    /// Run over `[batch, sequence, input_size]`, returning `(output, h)`.
    /// `initial_h` is an optional `[batch, hidden_size]`.
    #[pyo3(signature = (x, initial_h=None))]
    pub fn run(
        &self,
        x: &Tensor,
        initial_h: Option<&Tensor>,
    ) -> PyResult<(Tensor, Tensor)> {
        let initial = initial_h.map(|h| &h.inner);
        let (out, h) = self.inner.run(&x.inner, initial);
        Ok((Tensor { inner: out }, Tensor { inner: h }))
    }

    /// Forward: returns only the output tensor.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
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
        for (_, p) in self.inner.named_parameters() {
            p.set_value(p.value().to(dev));
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        "GRU".to_string()
    }
}
