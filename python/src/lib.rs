//! Python bindings for FastNN.
//!
//! Thin PyO3 layer over the existing Rust crate. No ML logic is duplicated here;
//! every method just delegates to `fastnn`.

use pyo3::prelude::*;

mod adam;
mod fns;
mod linear;
mod param;
mod relu;
mod sequential;
mod tensor;

pub use adam::Adam;
pub use fns::{cross_entropy, load, manual_seed, save};
pub use linear::Linear;
pub use param::Param;
pub use relu::ReLU;
pub use sequential::Sequential;
pub use tensor::Tensor;

/// Collect all module functions and classes into the `fastnn` Python module.
#[pymodule]
fn fastnn(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tensor>()?;
    m.add_class::<Param>()?;
    m.add_class::<Linear>()?;
    m.add_class::<ReLU>()?;
    m.add_class::<Sequential>()?;
    m.add_class::<Adam>()?;
    m.add_function(wrap_pyfunction!(cross_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(manual_seed, m)?)?;
    m.add_function(wrap_pyfunction!(save, m)?)?;
    m.add_function(wrap_pyfunction!(load, m)?)?;
    Ok(())
}
