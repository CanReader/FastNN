//! Autograd debugging: detect_anomaly and no_grad.

use pyo3::prelude::*;
use std::panic;

/// Run `fn` and surface any panic as a Python exception. Useful for wrapping
/// forward/backward calls during debugging so a Rust panic becomes a Python
/// traceback instead of aborting the interpreter. Returns the callback's value
/// on success and checks gradients for non-finite values during the wrapped
/// forward/backward operation.
#[pyfunction]
pub fn detect_anomaly(py: Python, f: Py<pyo3::PyAny>) -> PyResult<pyo3::PyObject> {
    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        ::fastnn::autograd::detect_anomaly(|| f.call0(py))
    }));
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(e),
        Err(err) => {
            // Try to extract a message from the panic payload
            if let Some(s) = err.downcast_ref::<&str>() {
                Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "anomaly detected: {s}"
                )))
            } else if let Some(s) = err.downcast_ref::<String>() {
                Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "anomaly detected: {s}"
                )))
            } else {
                Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "anomaly detected: non-finite gradient",
                ))
            }
        }
    }
}

/// Run `fn` without building an autograd graph.
#[pyfunction]
pub fn no_grad(py: Python, f: Py<pyo3::PyAny>) -> PyResult<pyo3::PyObject> {
    let result = ::fastnn::autograd::no_grad(|| f.call0(py))?;
    Ok(result)
}
