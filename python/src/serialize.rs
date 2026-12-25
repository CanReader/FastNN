//! Training checkpoints: save_training, load_training, safetensors.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::nn::sequential::Sequential;
use ::fastnn::serialize::{
    load_safetensors_tensors, load_tensors, save_safetensors_tensors, save_tensors,
};
use ::fastnn::tensor::Tensor as RustTensor;

/// Save model weights + step counter to a `.fdl` checkpoint file.
#[pyfunction]
pub fn save_training_py(
    py: Python,
    model: &Sequential,
    step: u64,
    path: &str,
) -> PyResult<()> {
    let params = model.named_parameters(py)?;
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();
    for (name, p) in params.iter() {
        let py_param = p.borrow(py);
        tensors.insert(format!("param/{name}"), py_param.inner.value());
    }
    tensors.insert(
        "meta/step".to_string(),
        RustTensor::from_vec(vec![step as f32], &[1]),
    );
    save_tensors(&tensors, path)
        .map_err(|e| PyRuntimeError::new_err(format!("save_training failed: {e}")))
}

/// Load model weights + step counter from a training checkpoint.
/// Returns the step the run stopped at (0 if not present).
#[pyfunction]
pub fn load_training_py(py: Python, model: &Sequential, path: &str) -> PyResult<u64> {
    let saved = load_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_training failed: {e}")))?;

    if !saved.contains_key("meta/step") {
        return Err(PyRuntimeError::new_err(
            "not a training checkpoint; it has no step counter. Use load() instead.",
        ));
    }

    let params = model.named_parameters(py)?;
    for (name, p) in params.iter() {
        let key = format!("param/{name}");
        if let Some(tensor) = saved.get(&key) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(
                    "load_training: parameter shape mismatch",
                ));
            }
            py_param.inner.set_value(tensor.clone());
        }
    }

    Ok(saved
        .get("meta/step")
        .map(|t| t.to_vec()[0] as u64)
        .unwrap_or(0))
}

/// Save model weights as safetensors (F32).
#[pyfunction]
pub fn save_safetensors_py(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let params = model.named_parameters(py)?;
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();
    for (name, p) in params.iter() {
        let py_param = p.borrow(py);
        tensors.insert(name.clone(), py_param.inner.value().cpu());
    }
    save_safetensors_tensors(&tensors, path)
        .map_err(|e| PyRuntimeError::new_err(format!("save_safetensors failed: {e}")))
}

/// Load weights from safetensors into a model. Returns (loaded, missing, unexpected).
#[pyfunction]
pub fn load_safetensors_py(
    py: Python,
    model: &Sequential,
    path: &str,
) -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let saved = load_safetensors_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_safetensors failed: {e}")))?;

    let params = model.named_parameters(py)?;
    let mut loaded = Vec::new();
    let mut missing = Vec::new();
    for (name, p) in params.iter() {
        if let Some(tensor) = saved.get(name) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(
                    "load_safetensors: parameter shape mismatch",
                ));
            }
            py_param.inner.set_value(tensor.clone());
            loaded.push(name.clone());
        } else {
            missing.push(name.clone());
        }
    }
    let model_keys: HashSet<String> = params.iter().map(|(n, _)| n.clone()).collect();
    let mut unexpected = Vec::new();
    for key in saved.keys() {
        if !model_keys.contains(key) {
            unexpected.push(key.clone());
        }
    }
    Ok((loaded, missing, unexpected))
}

/// Rename-map variant: `rename` is a list of (file_key, model_key) pairs.
#[pyfunction]
pub fn load_safetensors_renamed_py(
    py: Python,
    model: &Sequential,
    path: &str,
    rename: Vec<(String, String)>,
) -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let rename_map: HashMap<String, String> = rename.into_iter().collect();
    let saved = load_safetensors_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_safetensors_renamed failed: {e}")))?;

    let params = model.named_parameters(py)?;
    let mut loaded = Vec::new();
    let mut missing = Vec::new();
    for (name, p) in params.iter() {
        let effective = rename_map.get(name).map_or(name.as_str(), String::as_str);
        if let Some(tensor) = saved.get(effective) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(
                    "load_safetensors_renamed: parameter shape mismatch",
                ));
            }
            py_param.inner.set_value(tensor.clone());
            loaded.push(name.clone());
        } else {
            missing.push(name.clone());
        }
    }
    let model_keys: HashSet<String> = params.iter().map(|(n, _)| n.clone()).collect();
    let mut unexpected = Vec::new();
    for key in saved.keys() {
        if !model_keys.contains(key) {
            unexpected.push(key.clone());
        }
    }
    Ok((loaded, missing, unexpected))
}
