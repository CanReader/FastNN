//! Python bindings for FastNN.
//!
//! Thin PyO3 layer over the existing Rust crate. No ML logic is duplicated here;
//! every method just delegates to `fastnn`.

use pyo3::prelude::*;

mod data;
mod fns;
mod losses;
mod nn;
mod optim;
mod param;
mod schedule;
mod tensor;

pub use data::{Batch, DataLoader, Mnist, Split, TensorDataset};
pub use fns::{cross_entropy, load, manual_seed, save};
pub use losses::{
    bce, bce_with_logits, dice, focal_bce_with_logits, gaussian_nll, huber, kl_divergence, mae,
    mse, nll, poisson_nll, smooth_l1,
};
pub use nn::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm2d, Conv2d, Dropout, Embedding, Flatten, LayerNorm,
    Linear, MaxPool2d, ReLU, Reshape, RMSNorm, Sequential,
};
pub use optim::{Adam, AdamW, Adadelta, Adagrad, Ema, Lion, RAdam, RMSprop, SGD};
pub use param::Param;
pub use schedule::{Constant, CosineAnnealing, OneCycle, StepDecay};
pub use tensor::Tensor;

/// Collect all module functions and classes into the `fastnn` Python module.
#[pymodule]
fn fastnn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tensor>()?;
    m.add_class::<Param>()?;
    m.add_class::<TensorDataset>()?;
    m.add_class::<DataLoader>()?;
    m.add_class::<Batch>()?;
    m.add_class::<Mnist>()?;
    m.add_class::<Split>()?;
    m.add_class::<Linear>()?;
    m.add_class::<ReLU>()?;
    m.add_class::<Sequential>()?;
    m.add_class::<Adam>()?;
    m.add_class::<AdamW>()?;
    m.add_class::<SGD>()?;
    m.add_class::<RMSprop>()?;
    m.add_class::<Adagrad>()?;
    m.add_class::<Adadelta>()?;
    m.add_class::<RAdam>()?;
    m.add_class::<Lion>()?;
    m.add_class::<Ema>()?;
    m.add_class::<Conv2d>()?;
    m.add_class::<BatchNorm2d>()?;
    m.add_class::<LayerNorm>()?;
    m.add_class::<RMSNorm>()?;
    m.add_class::<Dropout>()?;
    m.add_class::<Embedding>()?;
    m.add_class::<Flatten>()?;
    m.add_class::<Reshape>()?;
    m.add_class::<MaxPool2d>()?;
    m.add_class::<AvgPool2d>()?;
    m.add_class::<AdaptiveAvgPool2d>()?;
    m.add_class::<Constant>()?;
    m.add_class::<OneCycle>()?;
    m.add_class::<StepDecay>()?;
    m.add_class::<CosineAnnealing>()?;
    m.add_function(wrap_pyfunction!(cross_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(mse, m)?)?;
    m.add_function(wrap_pyfunction!(mae, m)?)?;
    m.add_function(wrap_pyfunction!(bce, m)?)?;
    m.add_function(wrap_pyfunction!(bce_with_logits, m)?)?;
    m.add_function(wrap_pyfunction!(huber, m)?)?;
    m.add_function(wrap_pyfunction!(kl_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(nll, m)?)?;
    m.add_function(wrap_pyfunction!(dice, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_l1, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_nll, m)?)?;
    m.add_function(wrap_pyfunction!(poisson_nll, m)?)?;
    m.add_function(wrap_pyfunction!(focal_bce_with_logits, m)?)?;
    m.add_function(wrap_pyfunction!(manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    Ok(())
}
