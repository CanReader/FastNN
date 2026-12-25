//! Embedding — learnable `[vocab, dim]` table looked up by token id.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Embedding as RustEmbedding, Module};

/// A learnable `[vocab, dim]` table looked up by token id.
#[pyclass]
pub struct Embedding {
    pub(crate) inner: RustEmbedding,
}

#[pymethods]
impl Embedding {
    #[new]
    pub fn new(vocab: usize, dim: usize) -> Self {
        Self {
            inner: RustEmbedding::new(vocab, dim),
        }
    }

    /// Look up embeddings for `x` of shape `[...]`, returning `[..., dim]`.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        let ids: Vec<usize> = x.inner.to_vec().into_iter().map(|v| v as usize).collect();
        let mut shape: Vec<i64> = x.inner.shape().iter().map(|&d| d as i64).collect();
        shape.push(self.inner.dim() as i64);
        let result = self.inner.lookup(&ids);
        let reshaped = result
            .try_reshape(&shape)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Tensor {
            inner: reshaped,
        })
    }

    /// Look up a flat list of ids, giving `[ids.len(), dim]`.
    pub fn lookup(&self, ids: Vec<usize>) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.lookup(&ids),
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
        "Embedding".to_string()
    }
}
