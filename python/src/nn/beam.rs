//! BeamSearch — beam search decoding over any step function.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::fastnn::nn::BeamSearch as RustBeamSearch;

/// Beam search over any model that maps a sequence to next-token logits.
///
/// `step` is a Python callable `step(ids: list[int]) -> list[float]` returning logits.
#[pyclass]
pub struct BeamSearch {
    pub(crate) inner: RustBeamSearch,
}

#[pymethods]
impl BeamSearch {
    #[new]
    pub fn new(width: usize) -> PyResult<Self> {
        if width == 0 {
            return Err(PyValueError::new_err("beam width must be at least 1"));
        }
        Ok(Self {
            inner: RustBeamSearch::new(width),
        })
    }

    /// Exponent on length when comparing beams. 1.0 is per-token average.
    pub fn length_penalty(&mut self, penalty: f32) -> PyResult<()> {
        if !penalty.is_finite() || penalty <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "length_penalty must be positive, got {penalty}"
            )));
        }
        let old = std::mem::replace(&mut self.inner, RustBeamSearch::new(1));
        self.inner = old.length_penalty(penalty);
        Ok(())
    }

    /// A beam emitting this token is finished and stops growing.
    pub fn eos(&mut self, token: usize) {
        let old = std::mem::replace(&mut self.inner, RustBeamSearch::new(1));
        self.inner = old.eos(token);
    }

    /// Generate up to `max_tokens` ids after `start`.
    /// `step` is a Python callable `step(ids) -> logits`.
    pub fn decode(
        &self,
        py: Python,
        start: Vec<usize>,
        max_tokens: usize,
        step: Py<PyAny>,
    ) -> PyResult<Vec<usize>> {
        // The core callback is infallible; retain the original Python exception
        // and propagate it after decode returns instead of converting it to a panic.
        let mut callback_error = None;
        let step_closure = |ids: &[usize]| -> Vec<f32> {
            match step.call1(py, (ids.to_vec(),)).and_then(|o| o.extract(py)) {
                Ok(logits) => logits,
                Err(error) => {
                    callback_error = Some(error);
                    Vec::new()
                }
            }
        };
        let result = self.inner.decode(&start, max_tokens, step_closure);
        match callback_error {
            Some(error) => Err(error),
            None => Ok(result),
        }
    }

    fn __repr__(&self) -> String {
        "BeamSearch".to_string()
    }
}
