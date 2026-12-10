//! Classification metrics: accuracy, top-k accuracy, and a confusion matrix
//! with precision, recall and F1.
//!
//! These are plain functions and a small struct—no traits, no GPU code. They
//! operate on CPU tensors; move your tensors to the CPU first if you trained
//! on CUDA.
//!
//! ```
//! use fastnn::nn::metrics::accuracy;
//! use fastnn::tensor::Tensor;
//!
//! let logits = Tensor::from_vec(
//!     vec![0.1, 0.9, 0.0, 0.8, 0.1, 0.1],
//!     &[2, 3],
//! );
//! let targets = [1, 0];
//! assert!((accuracy(&logits, &targets) - 1.0).abs() < 1e-6);
//! ```

pub mod classification;

pub use classification::{ConfusionMatrix, accuracy, top_k_accuracy};
