//! TransformerStack — a stack of transformer blocks with final norm.

use pyo3::prelude::*;

use crate::nn::cache::StackCache;
use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, TransformerStack as RustTransformerStack};

/// A stack of transformer blocks with a final LayerNorm.
#[pyclass]
pub struct TransformerStack {
    pub(crate) inner: RustTransformerStack,
}

#[pymethods]
impl TransformerStack {
    /// A bidirectional encoder stack.
    #[staticmethod]
    pub fn encoder(
        model_dim: usize,
        heads: usize,
        hidden_dim: usize,
        layers: usize,
        dropout: f32,
    ) -> Self {
        Self {
            inner: RustTransformerStack::encoder(model_dim, heads, hidden_dim, layers, dropout),
        }
    }

    /// A causal decoder stack, GPT style.
    #[staticmethod]
    pub fn causal(
        model_dim: usize,
        heads: usize,
        hidden_dim: usize,
        layers: usize,
        dropout: f32,
    ) -> Self {
        Self {
            inner: RustTransformerStack::causal(model_dim, heads, hidden_dim, layers, dropout),
        }
    }

    /// A cache sized for this stack, ready for `forward_cached`.
    pub fn new_cache(&self) -> StackCache {
        StackCache {
            inner: self.inner.new_cache(),
        }
    }

    /// Forward with optional key padding mask in every block.
    #[pyo3(signature = (x, key_mask=None))]
    pub fn forward_masked(&self, x: &Tensor, key_mask: Option<&Tensor>) -> PyResult<Tensor> {
        let mask = key_mask.map(|m| &m.inner);
        Ok(Tensor {
            inner: self.inner.forward_masked(&x.inner, mask),
        })
    }

    /// Forward through per-block KV caches.
    pub fn forward_cached(&self, input: &Tensor, cache: &mut StackCache) -> PyResult<Tensor> {
        let out = self.inner.forward_cached(&input.inner, &mut cache.inner);
        Ok(Tensor { inner: out })
    }

    /// Plain forward through every block.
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

    /// Number of blocks.
    pub fn len(&self) -> usize {
        self.inner.blocks.len()
    }

    /// Whether the stack contains no blocks.
    pub fn is_empty(&self) -> bool {
        self.inner.blocks.is_empty()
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
        format!("TransformerStack({} blocks)", self.len())
    }
}
