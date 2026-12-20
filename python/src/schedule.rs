//! Learning-rate schedules.

use pyo3::prelude::*;

use ::fastnn::optim::{
    Constant as RustConstant, CosineAnnealing as RustCosineAnnealing, LrSchedule,
    StepDecay as RustStepDecay,
};

/// The same rate forever.
#[pyclass]
pub struct Constant {
    pub(crate) inner: RustConstant,
}

#[pymethods]
impl Constant {
    #[new]
    pub fn new(lr: f32) -> Self {
        Self {
            inner: RustConstant(lr),
        }
    }

    /// Learning rate at `step`.
    pub fn lr_at(&self, step: usize) -> f32 {
        LrSchedule::lr_at(&self.inner, step)
    }

    fn __repr__(&self) -> String {
        format!("Constant(lr={})", self.inner.0)
    }
}

/// Multiply by `gamma` every `every` steps.
#[pyclass]
pub struct StepDecay {
    pub(crate) inner: RustStepDecay,
}

#[pymethods]
impl StepDecay {
    #[new]
    pub fn new(base: f32, every: usize, gamma: f32) -> PyResult<Self> {
        if every == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "StepDecay: every must be > 0",
            ));
        }
        Ok(Self {
            inner: RustStepDecay::new(base, every, gamma),
        })
    }

    pub fn lr_at(&self, step: usize) -> f32 {
        LrSchedule::lr_at(&self.inner, step)
    }

    fn __repr__(&self) -> String {
        format!(
            "StepDecay(base={}, every={}, gamma={})",
            self.inner.base, self.inner.every, self.inner.gamma
        )
    }
}

/// Half a cosine from `base` down to `floor` over `total` steps.
#[pyclass]
pub struct CosineAnnealing {
    pub(crate) inner: RustCosineAnnealing,
}

#[pymethods]
impl CosineAnnealing {
    #[new]
    pub fn new(base: f32, total: usize) -> Self {
        Self {
            inner: RustCosineAnnealing::new(base, total),
        }
    }

    /// Stop decaying at `floor` instead of zero.
    pub fn floor(&mut self, floor: f32) {
        self.inner.floor = floor;
    }

    pub fn lr_at(&self, step: usize) -> f32 {
        LrSchedule::lr_at(&self.inner, step)
    }

    fn __repr__(&self) -> String {
        format!(
            "CosineAnnealing(base={}, total={})",
            self.inner.base, self.inner.total
        )
    }
}
