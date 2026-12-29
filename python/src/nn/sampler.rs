//! Sampler — drawing a token from logits (temperature, top-k, top-p, repetition penalty).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::mem;

use crate::tensor::Tensor;
use ::fastnn::nn::Sampler as RustSampler;

/// Turns logits into a token id: temperature, top-k, top-p, repetition penalty.
#[pyclass]
pub struct Sampler {
    pub(crate) inner: RustSampler,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl Sampler {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: RustSampler::new(),
        }
    }

    /// Always the most likely token (temperature = 0).
    #[staticmethod]
    pub fn greedy() -> Self {
        Self {
            inner: RustSampler::greedy(),
        }
    }

    /// Below 1.0 sharpens, above flattens, 0.0 is greedy.
    pub fn temperature(&mut self, temperature: f32) -> PyResult<()> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(PyValueError::new_err(format!(
                "temperature must be >= 0, got {temperature}"
            )));
        }
        let old = mem::replace(&mut self.inner, RustSampler::new());
        self.inner = old.temperature(temperature);
        Ok(())
    }

    /// Keep only the `k` most likely tokens before sampling.
    pub fn top_k(&mut self, k: usize) -> PyResult<()> {
        if k == 0 {
            return Err(PyValueError::new_err("top_k must be at least 1"));
        }
        let old = mem::replace(&mut self.inner, RustSampler::new());
        self.inner = old.top_k(k);
        Ok(())
    }

    /// Keep the smallest set whose probabilities sum to `p`.
    pub fn top_p(&mut self, p: f32) -> PyResult<()> {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(PyValueError::new_err(format!(
                "top_p must be in (0, 1], got {p}"
            )));
        }
        let old = mem::replace(&mut self.inner, RustSampler::new());
        self.inner = old.top_p(p);
        Ok(())
    }

    /// Discourage tokens already seen. 1.0 is off.
    pub fn repetition_penalty(&mut self, penalty: f32) -> PyResult<()> {
        if !penalty.is_finite() || penalty < 1.0 {
            return Err(PyValueError::new_err(format!(
                "repetition_penalty must be >= 1, got {penalty}"
            )));
        }
        let old = mem::replace(&mut self.inner, RustSampler::new());
        self.inner = old.repetition_penalty(penalty);
        Ok(())
    }

    /// Draw a token id from `logits`.
    pub fn sample(&self, logits: &Tensor) -> PyResult<usize> {
        Ok(self.inner.sample(&logits.inner))
    }

    /// Draw a token id, penalising tokens already seen in `history`.
    pub fn sample_with_history(&self, logits: &Tensor, history: Vec<usize>) -> PyResult<usize> {
        Ok(self.inner.sample_with_history(&logits.inner, &history))
    }

    fn __repr__(&self) -> String {
        "Sampler".to_string()
    }
}
