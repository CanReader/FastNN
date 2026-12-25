//! Classification metrics: accuracy, top-k accuracy, confusion matrix.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::metrics::{
    accuracy as rust_accuracy, top_k_accuracy as rust_top_k_accuracy, ConfusionMatrix as RustConfusionMatrix,
};

/// Fraction of correctly predicted classes.
#[pyfunction]
pub fn accuracy(preds: &Tensor, targets: Vec<usize>) -> PyResult<f32> {
    Ok(rust_accuracy(&preds.inner, &targets))
}

/// Fraction of examples whose true class is among the top-`k` logits.
#[pyfunction]
pub fn top_k_accuracy(preds: &Tensor, targets: Vec<usize>, k: usize) -> PyResult<f32> {
    Ok(rust_top_k_accuracy(&preds.inner, &targets, k))
}

/// Confusion matrix of shape `[num_classes, num_classes]`.
/// Rows are true classes, columns are predicted classes.
#[pyclass]
pub struct ConfusionMatrix {
    pub(crate) inner: RustConfusionMatrix,
}

#[pymethods]
impl ConfusionMatrix {
    #[new]
    pub fn new(num_classes: usize) -> Self {
        Self {
            inner: RustConfusionMatrix::new(num_classes),
        }
    }

    /// Number of classes.
    pub fn num_classes(&self) -> usize {
        self.inner.num_classes()
    }

    /// Read-only view of the matrix as `[[int, ...], ...]`.
    pub fn matrix(&self, _py: Python) -> PyResult<Vec<Vec<usize>>> {
        Ok(self.inner.matrix().to_vec())
    }

    /// Add one batch of predictions.
    pub fn add(&mut self, preds: &Tensor, targets: Vec<usize>) -> PyResult<()> {
        self.inner.add(&preds.inner, &targets);
        Ok(())
    }

    /// Total examples seen.
    pub fn total(&self) -> usize {
        self.inner.total()
    }

    /// Precision for class `class`.
    pub fn precision(&self, class: usize) -> PyResult<f32> {
        if class >= self.inner.num_classes() {
            return Err(PyValueError::new_err(format!(
                "class {} out of range for {} classes",
                class,
                self.inner.num_classes()
            )));
        }
        Ok(self.inner.precision(class))
    }

    /// Recall for class `class`.
    pub fn recall(&self, class: usize) -> PyResult<f32> {
        if class >= self.inner.num_classes() {
            return Err(PyValueError::new_err(format!(
                "class {} out of range for {} classes",
                class,
                self.inner.num_classes()
            )));
        }
        Ok(self.inner.recall(class))
    }

    /// F1 score for class `class`.
    pub fn f1(&self, class: usize) -> PyResult<f32> {
        if class >= self.inner.num_classes() {
            return Err(PyValueError::new_err(format!(
                "class {} out of range for {} classes",
                class,
                self.inner.num_classes()
            )));
        }
        Ok(self.inner.f1(class))
    }

    /// Macro-F1 over all classes.
    pub fn macro_f1(&self) -> f32 {
        self.inner.macro_f1()
    }

    /// Macro precision over all classes.
    pub fn macro_precision(&self) -> f32 {
        self.inner.macro_precision()
    }

    /// Macro recall over all classes.
    pub fn macro_recall(&self) -> f32 {
        self.inner.macro_recall()
    }

    fn __repr__(&self) -> String {
        format!("ConfusionMatrix(num_classes={})", self.inner.num_classes())
    }
}
