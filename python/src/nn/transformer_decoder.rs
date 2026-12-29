//! TransformerDecoder — a stack of decoder blocks with final norm.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, TransformerDecoder as RustTransformerDecoder};

/// A stack of decoder blocks with a final LayerNorm.
#[pyclass]
pub struct TransformerDecoder {
    pub(crate) inner: RustTransformerDecoder,
}

#[pymethods]
impl TransformerDecoder {
    #[new]
    pub fn new(
        model_dim: usize,
        heads: usize,
        hidden_dim: usize,
        layers: usize,
        dropout: f32,
    ) -> Self {
        Self {
            inner: RustTransformerDecoder::new(model_dim, heads, hidden_dim, layers, dropout),
        }
    }

    /// Decode `target` while attending over the encoder's `memory`.
    pub fn decode(&self, target: &Tensor, memory: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.decode(&target.inner, &memory.inner),
        })
    }

    /// Decode with an optional memory padding mask.
    #[pyo3(signature = (target, memory, memory_mask=None))]
    pub fn decode_masked(
        &self,
        target: &Tensor,
        memory: &Tensor,
        memory_mask: Option<&Tensor>,
    ) -> PyResult<Tensor> {
        let mask = memory_mask.map(|m| &m.inner);
        Ok(Tensor {
            inner: self.inner.decode_masked(&target.inner, &memory.inner, mask),
        })
    }

    /// Forward: attends over the input as its own memory.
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

    /// Named learnable parameters, preserving the Rust module's parameter names.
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
        "TransformerDecoder".to_string()
    }
}
