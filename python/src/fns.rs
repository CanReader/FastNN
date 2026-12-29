//! Core module-level functions: cross_entropy, checkpoint save/load, and seeding.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

use crate::nn::Sequential;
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

/// Save all named parameters and persistent buffers to a `.fdl` file.
#[pyfunction]
pub fn save(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();

    for (name, param) in model.named_parameters(py)? {
        let value = param.borrow(py).inner.value();
        tensors.insert(name, value.cpu());
    }
    for (name, buffer) in model.named_buffers(py)? {
        tensors.insert(name, buffer.inner.cpu());
    }

    save_tensors(&tensors, path).map_err(|e| PyRuntimeError::new_err(format!("save failed: {e}")))
}

/// Load named parameters and persistent buffers from a `.fdl` file.
///
/// The checkpoint must match the model exactly: missing, unexpected, or
/// shape-incompatible tensors are rejected before any model state is changed.
#[pyfunction]
pub fn load(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let mut saved =
        load_tensors(path).map_err(|e| PyRuntimeError::new_err(format!("load failed: {e}")))?;

    let named_params = model.named_parameters(py)?;
    let named_buffers = model.named_buffers(py)?;

    // Version-1 checkpoints written before named parameters used numeric keys
    // ("0", "1", ...). Map those keys to the current parameter order.
    let is_legacy_numeric = !saved.is_empty()
        && saved.keys().all(|key| {
            key.parse::<usize>()
                .is_ok_and(|index| index.to_string() == key.as_str())
        });
    if is_legacy_numeric {
        if !named_buffers.is_empty() {
            return Err(PyRuntimeError::new_err(
                "load failed: legacy numeric checkpoints do not contain persistent buffers; re-save the model with the current version",
            ));
        }
        if saved.len() != named_params.len() {
            return Err(PyRuntimeError::new_err(format!(
                "load failed: legacy checkpoint has {} parameters, expected {}",
                saved.len(),
                named_params.len()
            )));
        }

        let mut remapped = BTreeMap::new();
        for (index, (name, _)) in named_params.iter().enumerate() {
            let legacy_key = index.to_string();
            let tensor = saved.remove(&legacy_key).ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "load failed: legacy checkpoint is missing parameter '{legacy_key}'"
                ))
            })?;
            remapped.insert(name.clone(), tensor);
        }
        saved = remapped;
    }

    // Validate the complete key set and all shapes before mutating model state.
    let mut expected = BTreeMap::<String, Vec<usize>>::new();
    for (name, param) in &named_params {
        expected.insert(name.clone(), param.borrow(py).inner.shape());
    }
    for (name, buffer) in &named_buffers {
        expected.insert(name.clone(), buffer.inner.shape().to_vec());
    }

    let expected_keys: BTreeSet<&String> = expected.keys().collect();
    let saved_keys: BTreeSet<&String> = saved.keys().collect();

    if let Some(name) = expected_keys.difference(&saved_keys).next() {
        return Err(PyRuntimeError::new_err(format!(
            "load failed: checkpoint is missing tensor '{name}'"
        )));
    }
    if let Some(name) = saved_keys.difference(&expected_keys).next() {
        return Err(PyRuntimeError::new_err(format!(
            "load failed: checkpoint contains unexpected tensor '{name}'"
        )));
    }
    for (name, shape) in &expected {
        let tensor = &saved[name];
        if tensor.shape() != *shape {
            return Err(PyRuntimeError::new_err(format!(
                "load failed: tensor '{name}' has shape {:?}, expected {shape:?}",
                tensor.shape()
            )));
        }
    }

    // Restore parameters on their existing devices.
    for (name, param) in named_params {
        let py_param = param.borrow(py);
        let device = py_param.inner.value().device();
        py_param.inner.set_value(saved[&name].clone().to(device));
    }

    // Restore persistent buffers on their existing devices as well.
    for (name, _) in named_buffers {
        let value = Tensor {
            inner: saved[&name].clone(),
        };
        model.set_named_buffer(py, &name, &value)?;
    }

    Ok(())
}

/// Reseed the thread-local generator used by `Tensor::randn` / `Tensor::rand`.
/// Call this at the start of a test to make it deterministic.
#[pyfunction]
pub fn manual_seed(seed: u64) {
    rust_manual_seed(seed);
}
