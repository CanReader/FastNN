//! Module-level functions: cross_entropy, save, load.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::BTreeMap;

use crate::nn::sequential::Sequential;
use crate::tensor::Tensor;
use ::fastnn::nn::cross_entropy as rust_cross_entropy;
use ::fastnn::rng::manual_seed as rust_manual_seed;
use ::fastnn::serialize::{load_tensors, save_tensors};
use ::fastnn::tensor::Tensor as RustTensor;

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

/// Save a model's weights to a `.fdl` file using named parameter keys.
#[pyfunction]
pub fn save(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let params = model.named_parameters(py)?;
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();
    for (name, p) in params.iter() {
        let py_param = p.borrow(py);
        tensors.insert(name.clone(), py_param.inner.value());
    }
    save_tensors(&tensors, path).map_err(|e| PyRuntimeError::new_err(format!("save failed: {e}")))
}

/// Load weights from a `.fdl` file into a model using named parameter keys.
#[pyfunction]
pub fn load(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let saved =
        load_tensors(path).map_err(|e| PyRuntimeError::new_err(format!("load failed: {e}")))?;
    let params = model.named_parameters(py)?;
    for (name, p) in params.iter() {
        if let Some(tensor) = saved.get(name) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(
                    "load failed: parameter shape mismatch",
                ));
            }
            py_param.inner.set_value(tensor.clone());
        }
    }
    Ok(())
}

/// Reseed the thread-local generator used by `Tensor::randn` / `Tensor::rand`.
/// Call this at the start of a test to make it deterministic.
#[pyfunction]
pub fn manual_seed(seed: u64) {
    rust_manual_seed(seed);
}
