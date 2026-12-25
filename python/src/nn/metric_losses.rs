//! Losses on embedding geometry (pairs and triples).

use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::metric_losses::{
    contrastive as rust_contrastive, cosine_embedding as rust_cosine_embedding,
    info_nce as rust_info_nce, margin_ranking as rust_margin_ranking,
    triplet_margin as rust_triplet_margin,
};

/// Cosine embedding loss.
#[pyfunction]
pub fn cosine_embedding(
    a: &Tensor,
    b: &Tensor,
    targets: Vec<f32>,
    margin: f32,
) -> PyResult<Tensor> {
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
    Ok(Tensor {
        inner: rust_triplet_margin(
            &anchor.inner,
            &positive.inner,
            &negative.inner,
            margin,
        ),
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
    Ok(Tensor {
        inner: rust_margin_ranking(&x1.inner, &x2.inner, &targets, margin),
    })
}

/// Contrastive pair loss.
#[pyfunction]
pub fn contrastive(
    a: &Tensor,
    b: &Tensor,
    targets: Vec<f32>,
    margin: f32,
) -> PyResult<Tensor> {
    Ok(Tensor {
        inner: rust_contrastive(&a.inner, &b.inner, &targets, margin),
    })
}

/// InfoNCE loss.
#[pyfunction]
pub fn info_nce(queries: &Tensor, keys: &Tensor, temperature: f32) -> PyResult<Tensor> {
    Ok(Tensor {
        inner: rust_info_nce(&queries.inner, &keys.inner, temperature),
    })
}
