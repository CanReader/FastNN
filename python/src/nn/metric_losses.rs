//! Losses on embedding geometry (pairs and triples).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::metric_losses::{
    contrastive as rust_contrastive, cosine_embedding as rust_cosine_embedding,
    info_nce as rust_info_nce, margin_ranking as rust_margin_ranking,
    triplet_margin as rust_triplet_margin,
};

fn check_pair_inputs(a: &Tensor, b: &Tensor, name: &str) -> PyResult<usize> {
    let a_shape = a.inner.shape();
    let b_shape = b.inner.shape();
    if a_shape != b_shape {
        return Err(PyValueError::new_err(format!(
            "{name}: shape mismatch {a_shape:?} vs {b_shape:?}"
        )));
    }
    if a_shape.len() != 2 || a_shape[0] == 0 || a_shape[1] == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: inputs must have non-empty [batch, embedding_dim] shapes, got {a_shape:?}"
        )));
    }
    Ok(a_shape[0])
}
fn check_margin(margin: f32, name: &str) -> PyResult<()> {
    if !margin.is_finite() {
        return Err(PyValueError::new_err(format!(
            "{name}: margin must be finite"
        )));
    }
    Ok(())
}

/// Cosine embedding loss.
#[pyfunction]
pub fn cosine_embedding(
    a: &Tensor,
    b: &Tensor,
    targets: Vec<f32>,
    margin: f32,
) -> PyResult<Tensor> {
    let batch = check_pair_inputs(a, b, "cosine_embedding")?;
    if targets.len() != batch {
        return Err(PyValueError::new_err(format!(
            "cosine_embedding: {} targets for batch size {batch}",
            targets.len()
        )));
    }
    if targets
        .iter()
        .any(|t| !t.is_finite() || (*t != -1.0 && *t != 1.0))
    {
        return Err(PyValueError::new_err(
            "cosine_embedding: targets must contain only -1 or 1",
        ));
    }
    check_margin(margin, "cosine_embedding")?;
    Ok(Tensor {
        inner: rust_cosine_embedding(&a.inner, &b.inner, &targets, margin),
    })
}

/// Triplet margin loss.
#[pyfunction]
pub fn triplet_margin(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    margin: f32,
) -> PyResult<Tensor> {
    check_pair_inputs(anchor, positive, "triplet_margin")?;
    check_pair_inputs(anchor, negative, "triplet_margin")?;
    check_margin(margin, "triplet_margin")?;
    Ok(Tensor {
        inner: rust_triplet_margin(&anchor.inner, &positive.inner, &negative.inner, margin),
    })
}

/// Margin ranking loss.
#[pyfunction]
pub fn margin_ranking(
    x1: &Tensor,
    x2: &Tensor,
    targets: Vec<f32>,
    margin: f32,
) -> PyResult<Tensor> {
    if x1.inner.shape() != x2.inner.shape() || x1.inner.numel() == 0 {
        return Err(PyValueError::new_err(format!(
            "margin_ranking: x1 and x2 must have the same non-empty shape, got {:?} and {:?}",
            x1.inner.shape(),
            x2.inner.shape()
        )));
    }
    if targets.len() != x1.inner.numel() {
        return Err(PyValueError::new_err(format!(
            "margin_ranking: {} targets for {} scores",
            targets.len(),
            x1.inner.numel()
        )));
    }
    if targets
        .iter()
        .any(|t| !t.is_finite() || (*t != -1.0 && *t != 1.0))
    {
        return Err(PyValueError::new_err(
            "margin_ranking: targets must contain only -1 or 1",
        ));
    }
    check_margin(margin, "margin_ranking")?;
    Ok(Tensor {
        inner: rust_margin_ranking(&x1.inner, &x2.inner, &targets, margin),
    })
}

/// Contrastive pair loss.
#[pyfunction]
pub fn contrastive(a: &Tensor, b: &Tensor, targets: Vec<f32>, margin: f32) -> PyResult<Tensor> {
    let batch = check_pair_inputs(a, b, "contrastive")?;
    if targets.len() != batch {
        return Err(PyValueError::new_err(format!(
            "contrastive: {} targets for batch size {batch}",
            targets.len()
        )));
    }
    if targets
        .iter()
        .any(|t| !t.is_finite() || (*t != 0.0 && *t != 1.0))
    {
        return Err(PyValueError::new_err(
            "contrastive: targets must contain only 0 or 1",
        ));
    }
    check_margin(margin, "contrastive")?;
    Ok(Tensor {
        inner: rust_contrastive(&a.inner, &b.inner, &targets, margin),
    })
}

/// InfoNCE loss.
#[pyfunction]
pub fn info_nce(queries: &Tensor, keys: &Tensor, temperature: f32) -> PyResult<Tensor> {
    check_pair_inputs(queries, keys, "info_nce")?;
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(PyValueError::new_err(
            "info_nce: temperature must be finite and positive",
        ));
    }
    Ok(Tensor {
        inner: rust_info_nce(&queries.inner, &keys.inner, temperature),
    })
}
