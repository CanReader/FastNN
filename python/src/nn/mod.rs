//! Layers, losses and decoding helpers. Everything implements [`Module`], and a
//! layer's weights are shared [`Param`] handles so an optimizer can hold them too.
//!
//! - Layers: [`Conv1d`], [`Conv2d`], [`ConvTranspose1d`],
//!   [`ConvTranspose2d`], [`Dropout`], [`Embedding`], [`Flatten`],
//!   [`GELU`], [`GRU`], [`KvCache`], [`LSTM`], [`LayerNorm`], [`LeakyReLU`],
//!   [`Linear`], [`MaxPool2d`], [`MultiHeadAttention`],
//!   [`PositionalEncoding`], [`RMSNorm`], [`ReLU`], [`Reshape`],
//!   [`Sampler`], [`Sequential`], [`Sigmoid`], [`SiLU`], [`Softmax`], [`StackCache`], [`Tanh`].
//! - Transformers: [`MultiHeadAttention`], [`TransformerStack`] as an encoder or a
//!   causal decoder, [`TransformerDecoder`] with cross-attention, and the
//!   encoder-decoder [`Transformer`].
//! - Generation: [`KvCache`] and [`StackCache`] for incremental decoding,
//!   [`Sampler`] for temperature, top-k and top-p, and [`BeamSearch`].
//! - Metrics: [`accuracy`], [`top_k_accuracy`], [`ConfusionMatrix`].
//! - Metric losses: [`contrastive`], [`cosine_embedding`], [`info_nce`],
//!   [`margin_ranking`], [`triplet_margin`].

pub mod adaptiveavgpool2d;
pub mod avgpool2d;
pub mod batchnorm2d;
pub mod beam;
pub mod cache;
pub mod conv1d;
pub mod conv2d;
pub mod conv_transpose1d;
pub mod conv_transpose2d;
pub mod dropout;
pub mod embedding;
pub mod flatten;
pub mod gelu;
pub mod layernorm;
pub mod leaky_relu;
pub mod linear;
pub mod lstm;
pub mod gru;
pub mod maxpool2d;
pub mod metrics;
pub mod metric_losses;
pub mod attention;
pub mod positional_encoding;
pub mod rmsnorm;
pub mod relu;
pub mod reshape;
pub mod sampler;
pub mod sequential;
pub mod sigmoid;
pub mod softmax;
pub mod silu;
pub mod tanh;
pub mod transformer;
pub mod transformer_block;
pub mod transformer_decoder;
pub mod transformer_decoder_block;
pub mod transformer_stack;

pub use adaptiveavgpool2d::AdaptiveAvgPool2d;
pub use avgpool2d::AvgPool2d;
pub use batchnorm2d::BatchNorm2d;
pub use beam::BeamSearch;
pub use cache::{KvCache, StackCache};
pub use conv1d::Conv1d;
pub use conv2d::Conv2d;
pub use conv_transpose1d::ConvTranspose1d;
pub use conv_transpose2d::ConvTranspose2d;
pub use dropout::Dropout;
pub use embedding::Embedding;
pub use flatten::Flatten;
pub use gelu::GELU;
pub use layernorm::LayerNorm;
pub use leaky_relu::LeakyReLU;
pub use linear::Linear;
pub use lstm::LSTM;
pub use gru::GRU;
pub use maxpool2d::MaxPool2d;
pub use metrics::{accuracy, top_k_accuracy, ConfusionMatrix};
pub use metric_losses::{contrastive, cosine_embedding, info_nce, margin_ranking, triplet_margin};
pub use attention::MultiHeadAttention;
pub use positional_encoding::PositionalEncoding;
pub use rmsnorm::RMSNorm;
pub use relu::ReLU;
pub use reshape::Reshape;
pub use sampler::Sampler;
pub use sequential::Sequential;
pub use sigmoid::Sigmoid;
pub use softmax::Softmax;
pub use silu::SiLU;
pub use tanh::Tanh;
pub use transformer::Transformer;
pub use transformer_block::TransformerBlock;
pub use transformer_decoder::TransformerDecoder;
pub use transformer_decoder_block::TransformerDecoderBlock;
pub use transformer_stack::TransformerStack;
