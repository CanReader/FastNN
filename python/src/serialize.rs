//! Training checkpoints: save_training, load_training, safetensors.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::nn::sequential::Sequential;
use crate::optim::{Adadelta, Adagrad, Adam, AdamW, Lion, Lookahead, RAdam, RMSprop, SGD};
use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::optim::{Optimizer, OptimizerState};
use ::fastnn::serialize::{
    load_safetensors_tensors, load_tensors, save_safetensors_tensors, save_tensors,
};
use ::fastnn::tensor::Tensor as RustTensor;

// The .fdl tensor payload stores F32 values. Encode u64 counters as three
// base-2^22 limbs so every limb is represented exactly by an F32 value.
const COUNTER_RADIX: u64 = 1 << 22;
const COUNTER_LIMBS: usize = 3;

fn save_counter(tensors: &mut BTreeMap<String, RustTensor>, prefix: &str, value: u64) {
    let mut remaining = value;
    for index in 0..COUNTER_LIMBS {
        let limb = remaining % COUNTER_RADIX;
        remaining /= COUNTER_RADIX;
        tensors.insert(
            format!("{prefix}_{index}"),
            RustTensor::from_vec(vec![limb as f32], &[1]),
        );
    }
}

fn load_counter(
    saved: &BTreeMap<String, RustTensor>,
    prefix: &str,
    legacy_key: &str,
) -> PyResult<u64> {
    let first_limb = format!("{prefix}_0");
    if saved.contains_key(&first_limb) {
        let mut value = 0u64;
        let mut multiplier = 1u64;
        for index in 0..COUNTER_LIMBS {
            let key = format!("{prefix}_{index}");
            let tensor = saved.get(&key).ok_or_else(|| {
                PyRuntimeError::new_err(format!("load_training: checkpoint has no '{key}'"))
            })?;
            if tensor.shape() != [1] {
                return Err(PyRuntimeError::new_err(format!(
                    "load_training: counter '{key}' must contain exactly one value"
                )));
            }
            let raw = tensor.to_vec()[0];
            if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 || raw >= COUNTER_RADIX as f32 {
                return Err(PyRuntimeError::new_err(format!(
                    "load_training: invalid counter limb in '{key}'"
                )));
            }
            value =
                value
                    .checked_add((raw as u64).checked_mul(multiplier).ok_or_else(|| {
                        PyRuntimeError::new_err("load_training: counter overflow")
                    })?)
                    .ok_or_else(|| PyRuntimeError::new_err("load_training: counter overflow"))?;
            multiplier = multiplier.saturating_mul(COUNTER_RADIX);
        }
        return Ok(value);
    }

    // Read checkpoints written before exact counter limbs were introduced.
    let tensor = saved.get(legacy_key).ok_or_else(|| {
        PyRuntimeError::new_err(format!("load_training: checkpoint has no '{legacy_key}'"))
    })?;
    if tensor.shape() != [1] {
        return Err(PyRuntimeError::new_err(format!(
            "load_training: counter '{legacy_key}' must contain exactly one value"
        )));
    }
    let raw = tensor.to_vec()[0];
    // Legacy counters were stored as F32, so only finite, non-negative whole
    // values below 2^64 can be converted without saturating or truncating.
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 || raw >= (u64::MAX as f32) {
        return Err(PyRuntimeError::new_err(format!(
            "load_training: invalid counter '{legacy_key}'"
        )));
    }
    Ok(raw as u64)
}

/// Save model weights, persistent buffers, optimizer state, and step to `.fdl`.
#[pyfunction]
pub fn save_training_py(
    py: Python,
    model: &Sequential,
    optimizer: &Bound<'_, PyAny>,
    step: u64,
    path: &str,
) -> PyResult<()> {
    let params = model.named_parameters(py)?;
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();
    for (name, p) in params.iter() {
        let py_param = p.borrow(py);
        tensors.insert(format!("param/{name}"), py_param.inner.value().cpu());
    }
    for (name, buffer) in model.named_buffers(py)? {
        tensors.insert(format!("buffer/{name}"), buffer.inner.cpu());
    }
    let optimizer_kind = optimizer_kind(optimizer)?;
    let optimizer_lr = optimizer_lr(optimizer)?;
    let state = optimizer_state(optimizer)?;
    tensors.insert(
        "meta/optimizer/lr".to_string(),
        RustTensor::from_vec(vec![optimizer_lr], &[1]),
    );
    let optimizer_config = optimizer_config(optimizer)?;
    if !optimizer_config.is_empty() {
        tensors.insert(
            "meta/optimizer/config".to_string(),
            RustTensor::from_vec(optimizer_config.clone(), &[optimizer_config.len()]),
        );
    }
    tensors.insert(
        format!("meta/optimizer/{optimizer_kind}"),
        RustTensor::from_vec(vec![1.0], &[1]),
    );
    for (name, tensor) in state.tensors {
        tensors.insert(format!("optim/{name}"), tensor);
    }
    save_lookahead_state(optimizer, &mut tensors)?;
    // Keep legacy scalar keys for compatibility with Rust/core readers, and
    // write exact limbs for Python's lossless u64 restoration.
    tensors.insert(
        "meta/optim_steps".to_string(),
        RustTensor::from_vec(vec![state.steps as f32], &[1]),
    );
    tensors.insert(
        "meta/step".to_string(),
        RustTensor::from_vec(vec![step as f32], &[1]),
    );
    save_counter(&mut tensors, "meta/step_exact", step);
    save_counter(&mut tensors, "meta/optim_steps_exact", state.steps);
    save_tensors(&tensors, path)
        .map_err(|e| PyRuntimeError::new_err(format!("save_training failed: {e}")))
}

/// Restore model weights, persistent buffers, optimizer state, optimizer LR, and step.
/// Constructor-time optimizer hyperparameters must match the checkpoint.
/// Returns the step the run stopped at (0 if not present).
#[pyfunction]
pub fn load_training_py(
    py: Python,
    model: &Sequential,
    optimizer: &Bound<'_, PyAny>,
    path: &str,
) -> PyResult<u64> {
    let saved = load_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_training failed: {e}")))?;

    if !saved.contains_key("meta/step") {
        return Err(PyRuntimeError::new_err(
            "not a training checkpoint; it has no step counter. Use load() instead.",
        ));
    }

    // Validate every model tensor and all checkpoint metadata before mutating
    // either the model or optimizer. A malformed checkpoint must not leave a
    // half-restored training session.
    let params = model.named_parameters(py)?;
    let buffers = model.named_buffers(py)?;
    for (name, p) in params.iter() {
        let key = format!("param/{name}");
        let tensor = saved.get(&key).ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "load_training: checkpoint has no parameter '{name}'"
            ))
        })?;
        if p.borrow(py).inner.shape() != tensor.shape() {
            return Err(PyRuntimeError::new_err(format!(
                "load_training: parameter '{name}' shape mismatch"
            )));
        }
    }

    for (name, buffer) in &buffers {
        let key = format!("buffer/{name}");
        if let Some(tensor) = saved.get(&key) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_training: buffer '{name}' shape mismatch"
                )));
            }
        }
    }

    let kind = optimizer_kind(optimizer)?;
    let expected_optimizer_key = format!("meta/optimizer/{kind}");
    if !saved.contains_key(&expected_optimizer_key) {
        return Err(PyRuntimeError::new_err(format!(
            "load_training: checkpoint optimizer does not match {kind}"
        )));
    }
    let step = load_counter(&saved, "meta/step_exact", "meta/step")?;
    let optimizer_steps = load_counter(&saved, "meta/optim_steps_exact", "meta/optim_steps")?;
    // Older checkpoints predate optimizer LR persistence; keep the caller's
    // configured LR when loading those files.
    let restored_lr = match saved.get("meta/optimizer/lr") {
        Some(tensor) => {
            if tensor.shape() != [1] {
                return Err(PyRuntimeError::new_err(
                    "load_training: optimizer learning rate must contain exactly one value",
                ));
            }
            let lr = tensor.to_vec()[0];
            if !lr.is_finite() {
                return Err(PyRuntimeError::new_err(
                    "load_training: optimizer learning rate must be finite",
                ));
            }
            Some(lr)
        }
        None => None,
    };
    let expected_config = optimizer_config(optimizer)?;
    if let Some(tensor) = saved.get("meta/optimizer/config") {
        if tensor.shape() != [expected_config.len()] || tensor.to_vec() != expected_config {
            return Err(PyRuntimeError::new_err(
                "load_training: optimizer hyperparameters do not match the checkpoint",
            ));
        }
    }
    validate_optimizer_state_shapes(py, optimizer, &saved, &kind)?;
    let lookahead_state = validate_lookahead_state(optimizer, &saved)?;
    let mut state = OptimizerState::new(optimizer_steps);
    for (name, tensor) in &saved {
        if let Some(slot) = name.strip_prefix("optim/") {
            state.tensors.insert(slot.to_string(), tensor.clone());
        }
    }

    // Restore optimizer state only after all checkpoint/model validation passed.
    restore_optimizer_state(optimizer, state)?;
    if let Some(lr) = restored_lr {
        set_optimizer_lr(optimizer, lr)?;
    }
    restore_lookahead_state(optimizer, lookahead_state)?;

    for (name, p) in params.iter() {
        let tensor = &saved[&format!("param/{name}")];
        let py_param = p.borrow(py);
        py_param
            .inner
            .set_value(tensor.to(py_param.inner.value().device()));
    }
    for (name, buffer) in buffers {
        let key = format!("buffer/{name}");
        if let Some(tensor) = saved.get(&key) {
            model.set_named_buffer(
                py,
                &name,
                &Tensor {
                    inner: tensor.to(buffer.inner.device()),
                },
            )?;
        }
    }

    Ok(step)
}

/// Identify the concrete optimizer type so incompatible state cannot be loaded silently.
fn optimizer_kind(optimizer: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return Ok(format!("Lookahead<{}>", optimizer_kind(inner.bind(py))?));
    }
    if optimizer.extract::<PyRef<'_, Adam>>().is_ok() {
        return Ok("Adam".into());
    }
    if optimizer.extract::<PyRef<'_, AdamW>>().is_ok() {
        return Ok("AdamW".into());
    }
    if optimizer.extract::<PyRef<'_, SGD>>().is_ok() {
        return Ok("SGD".into());
    }
    if optimizer.extract::<PyRef<'_, RMSprop>>().is_ok() {
        return Ok("RMSprop".into());
    }
    if optimizer.extract::<PyRef<'_, Adagrad>>().is_ok() {
        return Ok("Adagrad".into());
    }
    if optimizer.extract::<PyRef<'_, Adadelta>>().is_ok() {
        return Ok("Adadelta".into());
    }
    if optimizer.extract::<PyRef<'_, RAdam>>().is_ok() {
        return Ok("RAdam".into());
    }
    if optimizer.extract::<PyRef<'_, Lion>>().is_ok() {
        return Ok("Lion".into());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "training checkpoints support Adam, AdamW, SGD, RMSprop, Adagrad, Adadelta, RAdam, Lion, and Lookahead wrapping one of these optimizers",
    ))
}

/// Extract the core optimizer state, unwrapping Lookahead decorators.
fn optimizer_state(optimizer: &Bound<'_, PyAny>) -> PyResult<OptimizerState> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return optimizer_state(inner.bind(py));
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adam>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, AdamW>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, SGD>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, RMSprop>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adagrad>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adadelta>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, RAdam>>() {
        return Ok(opt.inner.state());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lion>>() {
        return Ok(opt.inner.state());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "unsupported optimizer for save_training",
    ))
}

/// Read the effective learning rate, unwrapping optimizer decorators.
fn optimizer_lr(optimizer: &Bound<'_, PyAny>) -> PyResult<f32> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return optimizer_lr(inner.bind(py));
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adam>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, AdamW>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, SGD>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, RMSprop>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adagrad>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adadelta>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, RAdam>>() {
        return Ok(opt.inner.lr());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lion>>() {
        return Ok(opt.inner.lr());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "unsupported optimizer for training checkpoints",
    ))
}

/// Restore the saved learning rate, unwrapping optimizer decorators.
fn set_optimizer_lr(optimizer: &Bound<'_, PyAny>, lr: f32) -> PyResult<()> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return set_optimizer_lr(inner.bind(py), lr);
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adam>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, AdamW>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, SGD>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, RMSprop>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adagrad>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adadelta>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, RAdam>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Lion>>() {
        opt.inner.set_lr(lr);
        return Ok(());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "unsupported optimizer for training checkpoints",
    ))
}

/// Return constructor-time hyperparameters that cannot be changed after creation.
fn optimizer_config(optimizer: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return optimizer_config(inner.bind(py));
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, AdamW>>() {
        return Ok(opt.config.clone());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, SGD>>() {
        return Ok(opt.config.clone());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, RMSprop>>() {
        return Ok(opt.config.clone());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adagrad>>() {
        return Ok(opt.config.clone());
    }
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Adadelta>>() {
        return Ok(opt.config.clone());
    }
    if optimizer.extract::<PyRef<'_, Adam>>().is_ok()
        || optimizer.extract::<PyRef<'_, RAdam>>().is_ok()
        || optimizer.extract::<PyRef<'_, Lion>>().is_ok()
    {
        return Ok(Vec::new());
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "unsupported optimizer for training checkpoints",
    ))
}

/// Persist Lookahead's slow weights and synchronization position alongside its inner optimizer.
fn save_lookahead_state(
    optimizer: &Bound<'_, PyAny>,
    tensors: &mut BTreeMap<String, RustTensor>,
) -> PyResult<()> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        save_counter(tensors, "meta/lookahead/k", opt.k as u64);
        save_counter(tensors, "meta/lookahead/since_sync", opt.since_sync as u64);
        tensors.insert(
            "meta/lookahead/alpha".into(),
            RustTensor::from_vec(vec![opt.alpha], &[1]),
        );
        for (index, value) in opt.slow.iter().enumerate() {
            tensors.insert(format!("lookahead/slow/{index}"), value.cpu());
        }
    }
    Ok(())
}

/// Validate Lookahead metadata and shadow tensors before changing model or optimizer state.
fn validate_lookahead_state(
    optimizer: &Bound<'_, PyAny>,
    saved: &BTreeMap<String, RustTensor>,
) -> PyResult<Option<(Vec<RustTensor>, usize)>> {
    let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() else {
        return Ok(None);
    };
    let k = load_counter(saved, "meta/lookahead/k", "meta/lookahead/k_0")?;
    if k != opt.k as u64 {
        return Err(PyRuntimeError::new_err(
            "load_training: Lookahead k does not match",
        ));
    }
    let alpha = saved.get("meta/lookahead/alpha").ok_or_else(|| {
        PyRuntimeError::new_err("load_training: checkpoint has no Lookahead alpha")
    })?;
    if alpha.shape() != [1] || alpha.to_vec()[0] != opt.alpha {
        return Err(PyRuntimeError::new_err(
            "load_training: Lookahead alpha does not match",
        ));
    }
    let since_sync = load_counter(
        saved,
        "meta/lookahead/since_sync",
        "meta/lookahead/since_sync_0",
    )?;
    if since_sync >= k || since_sync > usize::MAX as u64 {
        return Err(PyRuntimeError::new_err(
            "load_training: invalid Lookahead sync position",
        ));
    }

    let mut slow = Vec::with_capacity(opt.slow.len());
    for (index, current) in opt.slow.iter().enumerate() {
        let key = format!("lookahead/slow/{index}");
        let tensor = saved.get(&key).ok_or_else(|| {
            PyRuntimeError::new_err(format!("load_training: checkpoint has no '{key}'"))
        })?;
        if tensor.shape() != current.shape() {
            return Err(PyRuntimeError::new_err(format!(
                "load_training: Lookahead slow weight {index} shape mismatch"
            )));
        }
        slow.push(tensor.to(current.device()));
    }
    Ok(Some((slow, since_sync as usize)))
}

/// Apply already-validated Lookahead shadow state.
fn restore_lookahead_state(
    optimizer: &Bound<'_, PyAny>,
    state: Option<(Vec<RustTensor>, usize)>,
) -> PyResult<()> {
    if let Some((slow, since_sync)) = state {
        let mut opt = optimizer.extract::<PyRefMut<'_, Lookahead>>()?;
        opt.slow = slow;
        opt.since_sync = since_sync;
    }
    Ok(())
}

/// Validate serialized optimizer slots against the parameters they belong to.
/// This must run before load_state: the core OptimizerState::take checks slot
/// indices, but tensor shape errors would otherwise surface during an update.
fn validate_optimizer_state_shapes(
    py: Python,
    optimizer: &Bound<'_, PyAny>,
    saved: &BTreeMap<String, RustTensor>,
    kind: &str,
) -> PyResult<()> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let inner = opt.inner.clone_ref(py);
        let inner_kind = optimizer_kind(inner.bind(py))?;
        return validate_optimizer_state_shapes(py, inner.bind(py), saved, &inner_kind);
    }

    let allowed_slots: &[&str] = match kind {
        "Adam" | "AdamW" | "RAdam" => &["moment1", "moment2"],
        "SGD" => &["velocity"],
        "RMSprop" => &["square_avg", "grad_avg", "momentum"],
        "Adagrad" => &["accumulator"],
        "Adadelta" => &["square_avg", "delta_avg"],
        "Lion" => &["momentum"],
        _ => {
            return Err(PyRuntimeError::new_err(format!(
                "load_training: unsupported optimizer state type '{kind}'"
            )));
        }
    };
    let params: Vec<Py<Param>> = optimizer.call_method0("parameters")?.extract()?;

    for (key, tensor) in saved {
        let Some(slot_key) = key.strip_prefix("optim/") else {
            continue;
        };
        let (slot, index) = slot_key.rsplit_once('/').ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "load_training: malformed optimizer state key '{key}'"
            ))
        })?;
        if !allowed_slots.contains(&slot) {
            return Err(PyRuntimeError::new_err(format!(
                "load_training: unexpected optimizer state slot '{slot}' for {kind}"
            )));
        }
        let index = index.parse::<usize>().map_err(|_| {
            PyRuntimeError::new_err(format!(
                "load_training: invalid parameter index in optimizer state key '{key}'"
            ))
        })?;
        let param = params.get(index).ok_or_else(|| {
            PyRuntimeError::new_err(format!(
                "load_training: optimizer state '{key}' has no matching parameter ({} parameters)",
                params.len()
            ))
        })?;
        let expected_shape = param.borrow(py).inner.shape();
        if tensor.shape() != expected_shape {
            return Err(PyRuntimeError::new_err(format!(
                "load_training: optimizer state '{key}' shape mismatch: expected {expected_shape:?}, got {:?}",
                tensor.shape()
            )));
        }
    }
    Ok(())
}

/// Restore serialized state into the supplied Python optimizer wrapper.
fn restore_optimizer_state(optimizer: &Bound<'_, PyAny>, state: OptimizerState) -> PyResult<()> {
    if let Ok(opt) = optimizer.extract::<PyRef<'_, Lookahead>>() {
        let py = optimizer.py();
        let inner = opt.inner.clone_ref(py);
        return restore_optimizer_state(inner.bind(py), state);
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adam>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, AdamW>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, SGD>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, RMSprop>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adagrad>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Adadelta>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, RAdam>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    if let Ok(mut opt) = optimizer.extract::<PyRefMut<'_, Lion>>() {
        return opt
            .inner
            .load_state(state)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "unsupported optimizer for load_training",
    ))
}

/// Save model weights and persistent buffers as safetensors (F32).
#[pyfunction]
pub fn save_safetensors_py(py: Python, model: &Sequential, path: &str) -> PyResult<()> {
    let params = model.named_parameters(py)?;
    let mut tensors: BTreeMap<String, RustTensor> = BTreeMap::new();
    for (name, p) in params.iter() {
        let py_param = p.borrow(py);
        tensors.insert(name.clone(), py_param.inner.value().cpu());
    }
    for (name, buffer) in model.named_buffers(py)? {
        tensors.insert(name, buffer.inner.cpu());
    }
    save_safetensors_tensors(&tensors, path)
        .map_err(|e| PyRuntimeError::new_err(format!("save_safetensors failed: {e}")))
}

/// Load weights and buffers from safetensors. Returns (loaded, missing, unexpected).
#[pyfunction]
pub fn load_safetensors_py(
    py: Python,
    model: &Sequential,
    path: &str,
) -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let saved = load_safetensors_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_safetensors failed: {e}")))?;

    let params = model.named_parameters(py)?;
    let buffers = model.named_buffers(py)?;

    // Validate all matched tensors first so a late mismatch cannot partially
    // overwrite earlier parameters or buffers.
    for (name, p) in &params {
        if let Some(tensor) = saved.get(name) {
            if p.borrow(py).inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors: parameter '{name}' shape mismatch"
                )));
            }
        }
    }
    for (name, buffer) in &buffers {
        if let Some(tensor) = saved.get(name) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors: buffer '{name}' shape mismatch"
                )));
            }
        }
    }

    let mut loaded = Vec::new();
    let mut missing = Vec::new();
    let mut model_keys = HashSet::new();

    for (name, p) in params.iter() {
        model_keys.insert(name.clone());
        if let Some(tensor) = saved.get(name) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors: parameter '{name}' shape mismatch"
                )));
            }
            py_param
                .inner
                .set_value(tensor.to(py_param.inner.value().device()));
            loaded.push(name.clone());
        } else {
            missing.push(name.clone());
        }
    }
    for (name, buffer) in buffers {
        model_keys.insert(name.clone());
        if let Some(tensor) = saved.get(&name) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors: buffer '{name}' shape mismatch"
                )));
            }
            model.set_named_buffer(
                py,
                &name,
                &Tensor {
                    inner: tensor.to(buffer.inner.device()),
                },
            )?;
            loaded.push(name);
        } else {
            missing.push(name);
        }
    }
    let unexpected = saved
        .keys()
        .filter(|key| !model_keys.contains(*key))
        .cloned()
        .collect();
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
    let rename_map: HashMap<String, String> = rename
        .into_iter()
        .map(|(file_key, model_key)| (model_key, file_key))
        .collect();
    let saved = load_safetensors_tensors(path)
        .map_err(|e| PyRuntimeError::new_err(format!("load_safetensors_renamed failed: {e}")))?;

    let params = model.named_parameters(py)?;
    let buffers = model.named_buffers(py)?;

    // Validate the complete rename mapping before applying any values.
    for (name, p) in &params {
        let file_key = rename_map.get(name).map_or(name.as_str(), String::as_str);
        if let Some(tensor) = saved.get(file_key) {
            if p.borrow(py).inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors_renamed: parameter '{name}' shape mismatch"
                )));
            }
        }
    }
    for (name, buffer) in &buffers {
        let file_key = rename_map.get(name).map_or(name.as_str(), String::as_str);
        if let Some(tensor) = saved.get(file_key) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors_renamed: buffer '{name}' shape mismatch"
                )));
            }
        }
    }

    let mut loaded = Vec::new();
    let mut missing = Vec::new();
    let mut used_file_keys: HashSet<String> = HashSet::new();

    for (name, p) in params.iter() {
        let file_key = rename_map.get(name).map_or(name.as_str(), String::as_str);
        if let Some(tensor) = saved.get(file_key) {
            let py_param = p.borrow(py);
            if py_param.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors_renamed: parameter '{name}' shape mismatch"
                )));
            }
            py_param
                .inner
                .set_value(tensor.to(py_param.inner.value().device()));
            loaded.push(name.clone());
            used_file_keys.insert(file_key.to_owned());
        } else {
            missing.push(name.clone());
        }
    }
    for (name, buffer) in buffers {
        let file_key = rename_map
            .get(&name)
            .cloned()
            .unwrap_or_else(|| name.clone());
        if let Some(tensor) = saved.get(&file_key) {
            if buffer.inner.shape() != tensor.shape() {
                return Err(PyRuntimeError::new_err(format!(
                    "load_safetensors_renamed: buffer '{name}' shape mismatch"
                )));
            }
            model.set_named_buffer(
                py,
                &name,
                &Tensor {
                    inner: tensor.to(buffer.inner.device()),
                },
            )?;
            loaded.push(name);
            used_file_keys.insert(file_key);
        } else {
            missing.push(name);
        }
    }
    let unexpected = saved
        .keys()
        .filter(|key| !used_file_keys.contains(key.as_str()))
        .cloned()
        .collect();
    Ok((loaded, missing, unexpected))
}
