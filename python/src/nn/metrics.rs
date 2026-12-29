//! Classification metrics: accuracy, top-k accuracy, confusion matrix.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::nn::metrics::{
    ConfusionMatrix as RustConfusionMatrix, accuracy as rust_accuracy,
    top_k_accuracy as rust_top_k_accuracy,
};

fn validate_predictions(
    preds: &Tensor,
    targets: &[usize],
    name: &str,
    allow_empty_batch: bool,
) -> PyResult<usize> {
    let shape = preds.inner.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "{name}: preds must be 2-D [batch, num_classes], got {shape:?}"
        )));
    }
    let (batch, classes) = (shape[0], shape[1]);
    if classes == 0 {
        return Err(PyValueError::new_err(format!(
            "{name}: num_classes must be positive"
        )));
    }
    if batch == 0 && !allow_empty_batch {
        return Err(PyValueError::new_err(format!(
            "{name}: batch must not be empty"
        )));
    }
    if targets.len() != batch {
        return Err(PyValueError::new_err(format!(
            "{name}: {} targets for batch size {batch}",
            targets.len()
        )));
    }
    if let Some((index, target)) = targets
        .iter()
        .enumerate()
        .find(|(_, target)| **target >= classes)
    {
        return Err(PyValueError::new_err(format!(
            "{name}: target at index {index} ({target}) is outside 0..{classes}"
        )));
    }
    Ok(classes)
}

/// Fraction of correctly predicted classes.
#[pyfunction]
pub fn accuracy(preds: &Tensor, targets: Vec<usize>) -> PyResult<f32> {
    validate_predictions(preds, &targets, "accuracy", false)?;
    Ok(rust_accuracy(&preds.inner, &targets))
}

/// Fraction of examples whose true class is among the top-k logits.
#[pyfunction]
pub fn top_k_accuracy(preds: &Tensor, targets: Vec<usize>, k: usize) -> PyResult<f32> {
    let classes = validate_predictions(preds, &targets, "top_k_accuracy", false)?;
    if k == 0 || k > classes {
        return Err(PyValueError::new_err(format!(
            "top_k_accuracy: k must be in 1..={classes}, got {k}"
        )));
    }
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
    pub fn new(num_classes: usize) -> PyResult<Self> {
        if num_classes == 0 {
            return Err(PyValueError::new_err(
                "ConfusionMatrix: num_classes must be positive",
            ));
        }
        Ok(Self {
            inner: RustConfusionMatrix::new(num_classes),
        })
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
        let shape = preds.inner.shape();
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "ConfusionMatrix.add: preds must be 2-D [batch, num_classes], got {shape:?}"
            )));
        }
        let (batch, prediction_classes) = (shape[0], shape[1]);
        let matrix_classes = self.inner.num_classes();
        if prediction_classes == 0 || prediction_classes > matrix_classes {
            return Err(PyValueError::new_err(format!(
                "ConfusionMatrix.add: predictions have {prediction_classes} classes, matrix supports 1..={matrix_classes}"
            )));
        }
        if targets.len() != batch {
            return Err(PyValueError::new_err(format!(
                "ConfusionMatrix.add: {} targets for batch size {batch}",
                targets.len()
            )));
        }
        if let Some((index, target)) = targets
            .iter()
            .enumerate()
            .find(|(_, target)| **target >= matrix_classes)
        {
            return Err(PyValueError::new_err(format!(
                "ConfusionMatrix.add: target at index {index} ({target}) is outside 0..{matrix_classes}"
            )));
        }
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
