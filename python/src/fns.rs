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
        tensors.insert(name.clone(), py_param.inner.value().cpu());
    }
    for (name, buffer) in model.named_buffers(py)? {
        tensors.insert(name, buffer.inner.cpu());
    }
    save_tensors(&tensors, path).map_err(|e| PyRuntimeError::new_err(format!("save failed: {e}")))
}

/// Load weights from a `.fdl` file into a model using named parameter keys.
#[pyfunction]
pub fn load(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let saved =
        load_tensors(path).map_err(|e| PyRuntimeError::new_err(format!("load failed: {e}")))?;
    let params = model.named_parameters(py)?;
    let buffers = model.named_buffers(py)?;

    // Validate the whole checkpoint before changing any model state.
    for (index, (name, p)) in params.iter().enumerate() {
        let tensor = saved
            .get(name)
            .or_else(|| saved.get(&index.to_string()))
            .ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "load failed: checkpoint has no parameter '{name}' (legacy key '{index}')"
                ))
            })?;
        if p.borrow(py).inner.shape() != tensor.shape() {
            return Err(PyRuntimeError::new_err(format!(
                "load failed: parameter '{name}' shape mismatch"
            )));
        }
    }
    for (name, buffer) in &buffers {
        if let Some(tensor) = saved.get(name) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load failed: buffer '{name}' shape mismatch"
                )));
            }
        }
    }

    for (index, (name, p)) in params.iter().enumerate() {
        // Older Python checkpoints used flat numeric keys ("0", "1", ...)
        // before parameters were given layer-scoped names ("0.0", "0.1", ...).
        let tensor = saved
            .get(name)
            .or_else(|| saved.get(&index.to_string()))
            .ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "load failed: checkpoint has no parameter '{name}' (legacy key '{index}')"
                ))
            })?;
        let py_param = p.borrow(py);
        if py_param.inner.shape() != tensor.shape() {
            return Err(PyRuntimeError::new_err(format!(
                "load failed: parameter '{name}' shape mismatch"
            )));
        }
        py_param
            .inner
            .set_value(tensor.to(py_param.inner.value().device()));
    }

    // Buffers were not present in older checkpoints; preserve their initialized
    // values when loading those files, but restore them whenever they exist.
    for (name, buffer) in buffers {
        if let Some(tensor) = saved.get(&name) {
            let device = buffer.inner.device();
            // Buffers are exposed as detached tensors; the BatchNorm layer owns
            // the shared Rust Buffer and will receive this through its setter.
            model.set_named_buffer(
                py,
                &name,
                &Tensor {
                    inner: tensor.to(device),
                },
            )?;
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
