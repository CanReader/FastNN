//! Data loading for Python: TensorDataset, DataLoader, Mnist, Split.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::tensor::Tensor;
use ::fastnn::data::{Dataset, Mnist as RustMnist, Split as RustSplit};
use ::fastnn::tensor::Tensor as RustTensor;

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

    /// Number of items.
    pub fn len(&self) -> usize {
        self.len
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
    pub inputs: Tensor,
    pub targets: Tensor,
}

#[pymethods]
impl Batch {
    /// Items in this batch.
    pub fn len(&self) -> usize {
        self.inputs.inner.dim(0)
    }

    /// Targets as class indices.
    pub fn labels(&self) -> Vec<usize> {
        self.targets
            .inner
            .to_vec()
            .into_iter()
            .map(|v| v as usize)
            .collect()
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
    pub fn new(
        inputs: &Tensor,
        targets: &Tensor,
        batch_size: usize,
    ) -> PyResult<Self> {
        if inputs.inner.dim(0) != targets.inner.dim(0) {
            return Err(PyValueError::new_err("inputs and targets must have same first dim"));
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

    /// Iterate over batches as Python tuples of (inputs, targets).
    pub fn iter<'py>(&self, _py: Python<'py>) -> PyResult<Vec<(Tensor, Tensor)>> {
        let mut order: Vec<usize> = (0..self.len).collect();
        if self.shuffle {
            use rand::seq::SliceRandom;
            let mut rng = rand::rng();
            order.shuffle(&mut rng);
        }

        let mut batches = Vec::new();
        let mut pos = 0;
        while pos < self.len {
            let remaining = self.len - pos;
            let size = remaining.min(self.batch_size);
            if size < self.batch_size && self.drop_last {
                break;
            }

            let inputs_batch = self.inputs.narrow(0, pos, size);
            let targets_batch = self.targets.narrow(0, pos, size);

            batches.push((Tensor { inner: inputs_batch }, Tensor { inner: targets_batch }));
            pos += size;
        }
        Ok(batches)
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
        let labels: Vec<f32> = dataset
            .labels()
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let targets = RustTensor::from_vec(labels, &[dataset.len(), 1]);
        Ok((Tensor { inner: images }, Tensor { inner: targets }))
    }
}
