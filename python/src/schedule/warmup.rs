//! Warmup — ramp up from zero over the first `steps`, then defer to an inner schedule.

use pyo3::prelude::*;

/// Warmup schedule wrapper around any inner schedule.
#[pyclass]
pub struct Warmup {
    inner: Py<pyo3::PyAny>,
    steps: usize,
}

#[pymethods]
impl Warmup {
    #[new]
    pub fn new(py: Python, inner: Py<pyo3::PyAny>, steps: usize) -> PyResult<Self> {
        // Validate the inner schedule has lr_at
        inner.bind(py).call_method1("lr_at", (0usize,))?;
        Ok(Self { inner, steps })
    }

    /// Learning rate at `step`.
    pub fn lr_at(&self, py: Python, step: usize) -> PyResult<f32> {
        let target: f32 = self
            .inner
            .bind(py)
            .call_method1("lr_at", (step,))?
            .extract()?;
        if step < self.steps {
            Ok(target * (step + 1) as f32 / self.steps as f32)
        } else {
            Ok(target)
        }
    }

    fn __repr__(&self) -> String {
        format!("Warmup(steps={})", self.steps)
    }
}
