//! Core module-level functions: cross_entropy and deterministic seeding.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::cross_entropy as rust_cross_entropy;
use ::fastnn::rng::manual_seed as rust_manual_seed;

/// Mean cross-entropy of raw `logits` `[batch, classes]` against integer class targets.
#[pyfunction]
pub fn cross_entropy(logits: &Tensor, targets: Vec<usize>) -> PyResult<Tensor> {
    let shape = logits.inner.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "cross_entropy expects [batch, classes], got {shape:?}"
        )));
    }
    let (batch, classes) = (shape[0], shape[1]);
    if targets.len() != batch {
        return Err(PyValueError::new_err(format!(
            "cross_entropy: {} targets for {batch} rows",
            targets.len()
        )));
    }
    if let Some(bad) = targets.iter().find(|&&t| t >= classes) {
        return Err(PyValueError::new_err(format!(
            "cross_entropy: target {bad} outside 0..{classes}"
        )));
    }
    Ok(Tensor {
        inner: rust_cross_entropy(&logits.inner, &targets),
    })
}

/// Reseed the thread-local generator used by `Tensor::randn` / `Tensor::rand`.
/// Call this at the start of a test to make it deterministic.
#[pyfunction]
pub fn manual_seed(seed: u64) {
    rust_manual_seed(seed);
}
