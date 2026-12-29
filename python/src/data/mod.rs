//! Data loading for Python: TensorDataset, DataLoader, Mnist, Split.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::data::{Dataset, Mnist as RustMnist, Split as RustSplit};
use ::fastnn::tensor::Tensor as RustTensor;

// Gather only the requested rows, preserving dimensions after the batch axis.
fn gather_rows(tensor: &RustTensor, indices: &[usize]) -> RustTensor {
    let shape = tensor.shape();
    let rows = shape[0];
    if rows == 0 {
        let mut output_shape = vec![0usize];
        output_shape.extend_from_slice(&shape[1..]);
        return RustTensor::zeros(&output_shape).to(tensor.device());
    }
    let columns = tensor.numel() / rows;
    let flat = tensor.reshape(&[rows as i64, columns as i64]);
    let selected = flat.index_select(indices);

    if shape.len() == 1 {
        selected.reshape(&[indices.len() as i64])
    } else {
        let mut output_shape = vec![indices.len() as i64];
        output_shape.extend(shape[1..].iter().map(|&dim| dim as i64));
        selected.reshape(&output_shape)
    }
}

/// A dataset holding inputs and targets as tensors.
#[pyclass]
pub struct TensorDataset {
    pub(crate) inner: RustTensor,
    pub(crate) targets: RustTensor,
    len: usize,
}

#[pymethods]
impl TensorDataset {
    #[new]
    pub fn new(inputs: &Tensor, targets: &Tensor) -> PyResult<Self> {
        if inputs.inner.ndim() == 0 || targets.inner.ndim() == 0 {
            return Err(PyValueError::new_err(
                "TensorDataset inputs and targets must have a batch dimension",
            ));
        }
        if inputs.inner.dim(0) != targets.inner.dim(0) {
            return Err(PyValueError::new_err(format!(
                "TensorDataset: {} inputs but {} targets",
                inputs.inner.dim(0),
                targets.inner.dim(0)
            )));
        }
        Ok(Self {
            inner: inputs.inner.clone(),
            targets: targets.inner.clone(),
            len: inputs.inner.dim(0),
        })
    }

    /// Return one (input, target) sample by index.
    pub fn get(&self, index: usize) -> PyResult<(Tensor, Tensor)> {
        if index >= self.len {
            return Err(PyValueError::new_err(format!(
                "TensorDataset index {index} out of range for length {}",
                self.len
            )));
        }
        let indices = [index];
        let input = gather_rows(&self.inner, &indices);
        let target = gather_rows(&self.targets, &indices);
        // A sample drops the batch axis for non-scalar feature/target tensors.
        // Rank-1 datasets intentionally keep a [1] feature/label vector.
        Ok((
            Tensor {
                inner: if self.inner.ndim() > 1 {
                    input.squeeze(0)
                } else {
                    input
                },
            },
            Tensor {
                inner: if self.targets.ndim() > 1 {
                    target.squeeze(0)
                } else {
                    target
                },
            },
        ))
    }

    /// Number of items.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Shape of one input, without batch dim.
    pub fn input_shape(&self) -> Vec<usize> {
        if self.inner.ndim() <= 1 {
            vec![1]
        } else {
            self.inner.shape()[1..].to_vec()
        }
    }

    /// Shape of one target, without batch dim.
    pub fn target_shape(&self) -> Vec<usize> {
        if self.targets.ndim() <= 1 {
            vec![1]
        } else {
            self.targets.shape()[1..].to_vec()
        }
    }
}

/// One batch.
#[pyclass]
pub struct Batch {
    inputs: Tensor,
    targets: Tensor,
}

#[pymethods]
impl Batch {
    #[new]
    pub fn new(inputs: PyRef<'_, Tensor>, targets: PyRef<'_, Tensor>) -> PyResult<Self> {
        if inputs.inner.ndim() == 0 || targets.inner.ndim() == 0 {
            return Err(PyValueError::new_err(
                "Batch inputs and targets must have a batch dimension",
            ));
        }
        if inputs.inner.dim(0) != targets.inner.dim(0) {
            return Err(PyValueError::new_err(format!(
                "Batch: {} inputs but {} targets",
                inputs.inner.dim(0),
                targets.inner.dim(0)
            )));
        }
        Ok(Self {
            inputs: (*inputs).clone(),
            targets: (*targets).clone(),
        })
    }

    #[getter]
    pub fn inputs(&self) -> Tensor {
        self.inputs.clone()
    }

    #[getter]
    pub fn targets(&self) -> Tensor {
        self.targets.clone()
    }

    /// Items in this batch.
    pub fn len(&self) -> usize {
        self.inputs.inner.dim(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Targets as class indices.
    pub fn labels(&self) -> PyResult<Vec<usize>> {
        if self.targets.inner.numel() != self.len() {
            return Err(PyValueError::new_err(format!(
                "batch labels require exactly one target value per sample, got {} values for {} samples",
                self.targets.inner.numel(),
                self.len()
            )));
        }
        self.targets
            .inner
            .to_vec()
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                if !value.is_finite()
                    || value < 0.0
                    || value.fract() != 0.0
                    || value as f64 >= usize::MAX as f64
                {
                    return Err(PyValueError::new_err(format!(
                        "batch label at index {index} must be a non-negative integer, got {value}"
                    )));
                }
                Ok(value as usize)
            })
            .collect()
    }
}

/// Lazy iterator over a single DataLoader epoch.
#[pyclass]
pub struct DataLoaderIter {
    inputs: RustTensor,
    targets: RustTensor,
    order: Option<Vec<usize>>,
    len: usize,
    batch_size: usize,
    drop_last: bool,
    position: usize,
}

#[pymethods]
impl DataLoaderIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self) -> Option<(Tensor, Tensor)> {
        if self.position >= self.len {
            return None;
        }
        let remaining = self.len - self.position;
        let size = remaining.min(self.batch_size);
        if size < self.batch_size && self.drop_last {
            self.position = self.len;
            return None;
        }

        let end = self.position + size;
        let indices = match &self.order {
            Some(order) => order[self.position..end].to_vec(),
            None => (self.position..end).collect(),
        };
        self.position = end;
        Some((
            Tensor {
                inner: gather_rows(&self.inputs, &indices),
            },
            Tensor {
                inner: gather_rows(&self.targets, &indices),
            },
        ))
    }
}

/// Simple DataLoader that slices two tensors into batches.
#[pyclass]
pub struct DataLoader {
    inputs: RustTensor,
    targets: RustTensor,
    batch_size: usize,
    shuffle: bool,
    drop_last: bool,
    len: usize,
}

#[pymethods]
impl DataLoader {
    #[new]
    pub fn new(inputs: &Tensor, targets: &Tensor, batch_size: usize) -> PyResult<Self> {
        if inputs.inner.ndim() == 0 || targets.inner.ndim() == 0 {
            return Err(PyValueError::new_err(
                "inputs and targets must have a batch dimension",
            ));
        }
        if inputs.inner.dim(0) != targets.inner.dim(0) {
            return Err(PyValueError::new_err(
                "inputs and targets must have same first dim",
            ));
        }
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be positive"));
        }
        Ok(Self {
            inputs: inputs.inner.clone(),
            targets: targets.inner.clone(),
            batch_size,
            shuffle: false,
            drop_last: false,
            len: inputs.inner.dim(0),
        })
    }

    /// Construct a loader directly from a TensorDataset.
    #[staticmethod]
    pub fn from_dataset(dataset: &TensorDataset, batch_size: usize) -> PyResult<Self> {
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be positive"));
        }
        Ok(Self {
            inputs: dataset.inner.clone(),
            targets: dataset.targets.clone(),
            batch_size,
            shuffle: false,
            drop_last: false,
            len: dataset.len,
        })
    }

    /// Reorder items each epoch.
    pub fn shuffle(&mut self, shuffle: bool) {
        self.shuffle = shuffle;
    }

    /// Skip the final short batch.
    pub fn drop_last(&mut self, drop_last: bool) {
        self.drop_last = drop_last;
    }

    /// Number of batches per epoch.
    pub fn batches(&self) -> usize {
        let n = self.len;
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// Create a lazy iterator over batches. Tensor data is gathered only by next().
    pub fn iter(&self) -> DataLoaderIter {
        let order = if self.shuffle {
            let mut order: Vec<usize> = (0..self.len).collect();
            ::fastnn::rng::shuffle(&mut order);
            Some(order)
        } else {
            None
        };
        DataLoaderIter {
            inputs: self.inputs.clone(),
            targets: self.targets.clone(),
            order,
            len: self.len,
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            position: 0,
        }
    }
}

/// Train / test split for MNIST.
#[pyclass]
pub struct Split {
    pub(crate) inner: RustSplit,
}

#[pymethods]
impl Split {
    #[staticmethod]
    pub fn train() -> Self {
        Self {
            inner: RustSplit::Train,
        }
    }

    #[staticmethod]
    pub fn test() -> Self {
        Self {
            inner: RustSplit::Test,
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            RustSplit::Train => "Split.Train".to_string(),
            RustSplit::Test => "Split.Test".to_string(),
        }
    }
}

/// MNIST dataset — downloads and caches once.
#[pyclass]
pub struct Mnist;

#[pymethods]
impl Mnist {
    /// Load MNIST inputs and targets as tensors.
    #[staticmethod]
    pub fn load(split: &Split) -> PyResult<(Tensor, Tensor)> {
        let rust_split = match split.inner {
            RustSplit::Train => ::fastnn::data::Split::Train,
            RustSplit::Test => ::fastnn::data::Split::Test,
        };
        let dataset = RustMnist::load(rust_split)
            .map_err(|e| PyValueError::new_err(format!("MNIST load failed: {e}")))?;
        let images = dataset.images();
        let labels: Vec<f32> = dataset.labels().into_iter().map(|v| v as f32).collect();
        let targets = RustTensor::from_vec(labels, &[dataset.len(), 1]);
        Ok((Tensor { inner: images }, Tensor { inner: targets }))
    }
}
