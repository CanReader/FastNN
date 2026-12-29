//! Transformer — encoder-decoder Transformer trunk.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{Module, Transformer as RustTransformer};

/// Encoder-decoder Transformer trunk. Embeddings and output head stay outside.
#[pyclass]
pub struct Transformer {
    pub(crate) inner: RustTransformer,
}

#[pymethods]
impl Transformer {
    #[new]
    pub fn new(
        model_dim: usize,
        heads: usize,
        hidden_dim: usize,
        encoder_layers: usize,
        decoder_layers: usize,
        dropout: f32,
    ) -> Self {
        Self {
            inner: RustTransformer::new(
                model_dim,
                heads,
                hidden_dim,
                encoder_layers,
                decoder_layers,
                dropout,
            ),
        }
    }

    /// Encode `source`, then decode `target` against it.
    pub fn run(&self, source: &Tensor, target: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.run(&source.inner, &target.inner),
        })
    }

    /// Run with a source padding mask.
    #[pyo3(signature = (source, target, source_mask=None))]
    pub fn run_masked(
        &self,
        source: &Tensor,
        target: &Tensor,
        source_mask: Option<&Tensor>,
    ) -> PyResult<Tensor> {
        let mask = source_mask.map(|m| &m.inner);
        Ok(Tensor {
            inner: self.inner.run_masked(&source.inner, &target.inner, mask),
        })
    }

    /// Forward: encodes and decodes the same sequence.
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
        "Transformer".to_string()
    }
}
