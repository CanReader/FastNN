//! Python bindings for FastNN.
//!
//! Thin PyO3 layer over the existing Rust crate. No ML logic is duplicated here;
//! every method just delegates to `fastnn`.

use pyo3::prelude::*;

mod autograd;
mod data;
mod fns;
mod losses;
mod nn;
mod optim;
mod param;
mod schedule;
mod serialize;
mod tensor;

pub use autograd::{detect_anomaly, no_grad};
pub use data::{Batch, DataLoader, DataLoaderIter, Mnist, Split, TensorDataset};
pub use fns::{cross_entropy, load, manual_seed, save};
pub use losses::{
    bce, bce_with_logits, dice, focal_bce_with_logits, gaussian_nll, huber, kl_divergence, mae,
    mse, nll, poisson_nll, smooth_l1,
};
pub use nn::{
    AdaptiveAvgPool2d, AvgPool2d, BatchNorm2d, BeamSearch, ConfusionMatrix, Conv1d, Conv2d,
    ConvTranspose1d, ConvTranspose2d, Dropout, Embedding, Flatten, GELU, GRU, KvCache, LSTM,
    LayerNorm, LeakyReLU, Linear, MaxPool2d, MultiHeadAttention, PositionalEncoding, RMSNorm, ReLU,
    Reshape, Sampler, Sequential, SiLU, Sigmoid, Softmax, StackCache, Tanh, Transformer,
    TransformerBlock, TransformerDecoder, TransformerDecoderBlock, TransformerStack, accuracy,
    contrastive, cosine_embedding, info_nce, margin_ranking, top_k_accuracy, triplet_margin,
};
pub use optim::{Adadelta, Adagrad, Adam, AdamW, Ema, Lion, Lookahead, RAdam, RMSprop, SGD};
pub use param::Param;
pub use schedule::{Constant, CosineAnnealing, OneCycle, StepDecay, Warmup};
pub use serialize::{
    load_safetensors_py, load_safetensors_renamed_py, load_training_py, save_safetensors_py,
    save_training_py,
};
pub use tensor::Tensor;

/// Collect all module functions and classes into the `fastnn` Python module.
#[pymodule]
fn fastnn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tensor>()?;
    m.add_class::<Param>()?;
    m.add_class::<TensorDataset>()?;
    m.add_class::<DataLoader>()?;
    m.add_class::<DataLoaderIter>()?;
    m.add_class::<Batch>()?;
    m.add_class::<Mnist>()?;
    m.add_class::<Split>()?;
    m.add_class::<Linear>()?;
    m.add_class::<ReLU>()?;
    m.add_class::<Sigmoid>()?;
    m.add_class::<Tanh>()?;
    m.add_class::<GELU>()?;
    m.add_class::<SiLU>()?;
    m.add_class::<Softmax>()?;
    m.add_class::<LeakyReLU>()?;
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
    m.add_class::<Lookahead>()?;
    m.add_class::<Conv2d>()?;
    m.add_class::<Conv1d>()?;
    m.add_class::<ConvTranspose2d>()?;
    m.add_class::<ConvTranspose1d>()?;
    m.add_class::<BatchNorm2d>()?;
    m.add_class::<LayerNorm>()?;
    m.add_class::<RMSNorm>()?;
    m.add_class::<Dropout>()?;
    m.add_class::<Embedding>()?;
    m.add_class::<PositionalEncoding>()?;
    m.add_class::<Flatten>()?;
    m.add_class::<Reshape>()?;
    m.add_class::<MaxPool2d>()?;
    m.add_class::<AvgPool2d>()?;
    m.add_class::<AdaptiveAvgPool2d>()?;
    m.add_class::<MultiHeadAttention>()?;
    m.add_class::<LSTM>()?;
    m.add_class::<GRU>()?;
    m.add_class::<TransformerBlock>()?;
    m.add_class::<TransformerStack>()?;
    m.add_class::<TransformerDecoderBlock>()?;
    m.add_class::<TransformerDecoder>()?;
    m.add_class::<Transformer>()?;
    m.add_class::<KvCache>()?;
    m.add_class::<StackCache>()?;
    m.add_class::<Sampler>()?;
    m.add_class::<BeamSearch>()?;
    m.add_class::<ConfusionMatrix>()?;
    m.add_class::<Constant>()?;
    m.add_class::<OneCycle>()?;
    m.add_class::<StepDecay>()?;
    m.add_class::<CosineAnnealing>()?;
    m.add_class::<Warmup>()?;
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
    m.add_function(wrap_pyfunction!(cosine_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(triplet_margin, m)?)?;
    m.add_function(wrap_pyfunction!(margin_ranking, m)?)?;
    m.add_function(wrap_pyfunction!(contrastive, m)?)?;
    m.add_function(wrap_pyfunction!(info_nce, m)?)?;
    m.add_function(wrap_pyfunction!(accuracy, m)?)?;
    m.add_function(wrap_pyfunction!(top_k_accuracy, m)?)?;
    m.add_function(wrap_pyfunction!(manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(detect_anomaly, m)?)?;
    m.add_function(wrap_pyfunction!(no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    m.add_function(wrap_pyfunction!(save_training_py, m)?)?;
    m.add_function(wrap_pyfunction!(load_training_py, m)?)?;
    m.add_function(wrap_pyfunction!(save_safetensors_py, m)?)?;
    m.add_function(wrap_pyfunction!(load_safetensors_py, m)?)?;
    m.add_function(wrap_pyfunction!(load_safetensors_renamed_py, m)?)?;
    Ok(())
}
