//! Optimizers: SGD, AdamW, RMSprop, Adagrad, Adadelta, RAdam, Lion, Ema,
//! Lookahead.

pub mod adagrad;
pub mod adam;
pub mod adamw;
// Adadelta lives in adagrad.rs
pub mod ema;
pub mod lion;
pub mod lookahead;
pub mod radam;
pub mod rmsprop;
pub mod sgd;

pub use adagrad::Adadelta;
pub use adagrad::Adagrad;
pub use adam::Adam;
pub use adamw::AdamW;
pub use ema::Ema;
pub use lion::Lion;
pub use lookahead::Lookahead;
pub use radam::RAdam;
pub use rmsprop::RMSprop;
pub use sgd::SGD;
