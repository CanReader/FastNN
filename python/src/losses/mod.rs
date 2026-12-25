//! Loss functions.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::loss::{
    bce as loss_bce, bce_with_logits as loss_bce_with_logits, dice as loss_dice,
    focal_bce_with_logits as loss_focal_bce_with_logits, gaussian_nll as loss_gaussian_nll,
    huber as loss_huber, kl_divergence as loss_kl_divergence, mae as loss_mae, mse as loss_mse,
    nll as loss_nll, poisson_nll as loss_poisson_nll, smooth_l1 as loss_smooth_l1,
};

fn check_same_shape(a: &Tensor, b: &Tensor, name: &str) -> PyResult<()> {
    if a.inner.shape() != b.inner.shape() {
        return Err(PyValueError::new_err(format!(
            "{name}: shape mismatch {:?} vs {:?}",
            a.inner.shape(),
            b.inner.shape()
        )));
    }
    Ok(())
}

/// Mean squared error.
#[pyfunction]
pub fn mse(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "mse")?;
    Ok(Tensor {
        inner: loss_mse(&prediction.inner, &target.inner),
    })
}

/// Mean absolute error.
#[pyfunction]
pub fn mae(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "mae")?;
    Ok(Tensor {
        inner: loss_mae(&prediction.inner, &target.inner),
    })
}

/// Binary cross-entropy over probabilities.
#[pyfunction]
pub fn bce(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "bce")?;
    Ok(Tensor {
        inner: loss_bce(&prediction.inner, &target.inner),
    })
}

/// Binary cross-entropy from logits.
#[pyfunction]
pub fn bce_with_logits(logits: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(logits, target, "bce_with_logits")?;
    Ok(Tensor {
        inner: loss_bce_with_logits(&logits.inner, &target.inner),
    })
}

/// Huber loss with `delta`.
#[pyfunction]
pub fn huber(prediction: &Tensor, target: &Tensor, delta: f32) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "huber")?;
    Ok(Tensor {
        inner: loss_huber(&prediction.inner, &target.inner, delta),
    })
}

/// KL divergence between prediction and target.
#[pyfunction]
pub fn kl_divergence(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "kl_divergence")?;
    Ok(Tensor {
        inner: loss_kl_divergence(&prediction.inner, &target.inner),
    })
}

/// Negative log-likelihood over rows of log-probabilities.
#[pyfunction]
pub fn nll(log_probs: &Tensor, targets: Vec<usize>) -> PyResult<Tensor> {
    Ok(Tensor {
        inner: loss_nll(&log_probs.inner, &targets),
    })
}

/// Dice loss.
#[pyfunction]
pub fn dice(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "dice")?;
    Ok(Tensor {
        inner: loss_dice(&prediction.inner, &target.inner),
    })
}

/// Smooth L1 loss (Huber with delta=1).
#[pyfunction]
pub fn smooth_l1(prediction: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(prediction, target, "smooth_l1")?;
    Ok(Tensor {
        inner: loss_smooth_l1(&prediction.inner, &target.inner),
    })
}

/// Gaussian negative log-likelihood.
#[pyfunction]
pub fn gaussian_nll(mean: &Tensor, log_variance: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    if mean.inner.shape() != target.inner.shape() || mean.inner.shape() != log_variance.inner.shape()
    {
        return Err(PyValueError::new_err(
            "gaussian_nll: shape mismatch",
        ));
    }
    Ok(Tensor {
        inner: loss_gaussian_nll(&mean.inner, &log_variance.inner, &target.inner),
    })
}

/// Poisson negative log-likelihood.
#[pyfunction]
pub fn poisson_nll(log_rate: &Tensor, target: &Tensor) -> PyResult<Tensor> {
    check_same_shape(log_rate, target, "poisson_nll")?;
    Ok(Tensor {
        inner: loss_poisson_nll(&log_rate.inner, &target.inner),
    })
}

/// Focal BCE from logits.
#[pyfunction]
pub fn focal_bce_with_logits(
    logits: &Tensor,
    target: &Tensor,
    gamma: f32,
    alpha: f32,
) -> PyResult<Tensor> {
    check_same_shape(logits, target, "focal_bce_with_logits")?;
    Ok(Tensor {
        inner: loss_focal_bce_with_logits(&logits.inner, &target.inner, gamma, alpha),
    })
}
