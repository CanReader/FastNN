//! TransformerBlock — one pre-norm transformer block.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, TransformerBlock as RustTransformerBlock};

/// One pre-norm transformer block: attention then feed-forward, each residual.
#[pyclass]
pub struct TransformerBlock {
    pub(crate) inner: RustTransformerBlock,
}

#[pymethods]
impl TransformerBlock {
    /// An encoder block: every position sees every other.
    #[staticmethod]
    pub fn encoder(model_dim: usize, heads: usize, hidden_dim: usize, dropout: f32) -> Self {
        Self {
            inner: RustTransformerBlock::encoder(model_dim, heads, hidden_dim, dropout),
        }
    }

    /// A decoder block: each position sees only itself and what came before.
    #[staticmethod]
    pub fn causal(model_dim: usize, heads: usize, hidden_dim: usize, dropout: f32) -> Self {
        Self {
            inner: RustTransformerBlock::causal(model_dim, heads, hidden_dim, dropout),
        }
    }

    /// Forward with optional key padding mask, `[batch, len]`, 1 for real positions.
    #[pyo3(signature = (x, key_mask=None))]
    pub fn forward_masked(&self, x: &Tensor, key_mask: Option<&Tensor>) -> PyResult<Tensor> {
        let mask = key_mask.map(|m| &m.inner);
        Ok(Tensor {
            inner: self.inner.forward_masked(&x.inner, mask),
        })
    }

    /// Forward through a KV cache. Inference only, causal blocks only.
    pub fn forward_cached(
        &self,
        input: &Tensor,
        cache: &mut crate::nn::cache::KvCache,
    ) -> PyResult<Tensor> {
        let out = self.inner.forward_cached(&input.inner, &mut cache.inner);
        Ok(Tensor { inner: out })
    }

    /// Self-attention forward.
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
        "TransformerBlock".to_string()
    }
}
