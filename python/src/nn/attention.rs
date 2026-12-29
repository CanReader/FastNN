//! Multi-head scaled dot-product attention.

use pyo3::prelude::*;

use crate::nn::cache::KvCache;
use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, MultiHeadAttention as RustMultiHeadAttention};

/// Multi-head attention over `[batch, sequence, embed_dim]`.
#[pyclass]
pub struct MultiHeadAttention {
    pub(crate) inner: RustMultiHeadAttention,
}

#[pymethods]
impl MultiHeadAttention {
    #[new]
    pub fn new(embed_dim: usize, heads: usize, dropout: f32) -> PyResult<Self> {
        Ok(Self {
            inner: RustMultiHeadAttention::new(embed_dim, heads, dropout),
        })
    }

    /// Attend from `query` over `key`/`value`. With `causal`, position `i` sees only `≤ i`.
    pub fn attend(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        causal: bool,
    ) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self
                .inner
                .attend(&query.inner, &key.inner, &value.inner, causal),
        })
    }

    /// Attend with an optional key padding mask, `[batch, kv_len]`, 1 for real keys.
    #[pyo3(signature = (query, key, value, causal, key_mask=None))]
    pub fn attend_masked(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        causal: bool,
        key_mask: Option<&Tensor>,
    ) -> PyResult<Tensor> {
        let mask = key_mask.map(|m| &m.inner);
        Ok(Tensor {
            inner: self
                .inner
                .attend_masked(&query.inner, &key.inner, &value.inner, causal, mask),
        })
    }

    /// Causal self-attention over `input` extended with `cache` (inference only).
    pub fn attend_cached(&self, input: &Tensor, cache: &mut KvCache) -> PyResult<Tensor> {
        let out = self.inner.attend_cached(&input.inner, &mut cache.inner);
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

    /// Named learnable parameters, preserving the Rust layer's parameter names.
    pub fn named_parameters(&self, py: Python) -> PyResult<Vec<(String, Py<Param>)>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(name, p)| Ok((name, Py::new(py, Param { inner: p })?)))
            .collect()
    }

    /// Training mode (enables dropout).
    pub fn train(&self) {
        self.inner.train();
    }

    /// Inference mode (disables dropout).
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
        "MultiHeadAttention".to_string()
    }
}
