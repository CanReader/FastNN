//! Tensor — n-dimensional f32 array with autograd.

use numpy::{IxDyn, PyArray, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::fastnn::tensor::{Device, Tensor as RustTensor};

/// n-dimensional f32 array with autograd.
#[pyclass]
#[derive(Clone)]
pub struct Tensor {
    pub(crate) inner: RustTensor,
}

#[pymethods]
impl Tensor {
    #[new]
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> PyResult<Self> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(PyValueError::new_err(format!(
                "Tensor::new: {} values do not fill shape {:?} ({} elements)",
                data.len(),
                shape,
                expected
            )));
        }
        Ok(Self {
            inner: RustTensor::from_vec(data, &shape),
        })
    }

    /// All zeros of `shape`.
    #[staticmethod]
    pub fn zeros(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self {
            inner: RustTensor::from_vec(vec![0.0f32; numel], &shape),
        }
    }

    /// All ones of `shape`.
    #[staticmethod]
    pub fn ones(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self {
            inner: RustTensor::from_vec(vec![1.0f32; numel], &shape),
        }
    }

    /// Standard normal samples of `shape`.
    #[staticmethod]
    pub fn randn(shape: Vec<usize>) -> Self {
        Self {
            inner: RustTensor::randn(&shape),
        }
    }

    /// Build from a NumPy array (any dimensionality).
    #[staticmethod]
    pub fn from_numpy<'py>(
        _py: Python<'py>,
        arr: Bound<'py, PyArray<f32, IxDyn>>,
    ) -> PyResult<Self> {
        let shape: Vec<usize> = arr.shape().to_vec();
        // `as_array()` iterates in logical order regardless of contiguity, so this
        // works for non-contiguous slices too (unlike `to_vec()` which panics).
        let data: Vec<f32> = unsafe { arr.as_array().iter().copied().collect() };
        Ok(Self {
            inner: RustTensor::from_vec(data, &shape),
        })
    }

    /// Convert to a NumPy array.
    pub fn to_numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray<f32, IxDyn>>> {
        let shape = self.inner.shape();
        let data = self.inner.to_vec();
        let py_array = unsafe { PyArray::<f32, IxDyn>::new(py, shape, false) };
        unsafe {
            let slice = py_array.as_slice_mut()?;
            slice.copy_from_slice(&data);
        }
        Ok(py_array)
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.inner.numel()
    }

    /// Shape as a list of ints.
    pub fn shape(&self) -> Vec<usize> {
        self.inner.shape().to_vec()
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    /// Host copy of the data.
    pub fn to_vec(&self) -> Vec<f32> {
        self.inner.to_vec()
    }

    /// The one value in a single-element tensor.
    pub fn item(&self) -> PyResult<f32> {
        if self.inner.numel() != 1 {
            return Err(PyValueError::new_err(format!(
                "Tensor::item() needs one element, got shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(self.inner.item())
    }

    /// `self + other` (broadcasting).
    pub fn add(&self, other: &Tensor) -> Tensor {
        Tensor {
            inner: self.inner.add(&other.inner),
        }
    }

    /// `self + other` (broadcasting) — enables `a + b` syntax.
    pub fn __add__(&self, other: &Tensor) -> Tensor {
        self.add(other)
    }

    /// `self * other` element-wise (broadcasting).
    pub fn mul(&self, other: &Tensor) -> Tensor {
        Tensor {
            inner: self.inner.mul(&other.inner),
        }
    }

    /// `self * other` element-wise (broadcasting) — enables `a * b` syntax.
    pub fn __mul__(&self, other: &Tensor) -> Tensor {
        self.mul(other)
    }

    /// `self @ other` (matmul).
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        Tensor {
            inner: self.inner.matmul(&other.inner),
        }
    }

    /// `self @ other` (matmul) — enables `a @ b` syntax.
    pub fn __matmul__(&self, other: &Tensor) -> Tensor {
        self.matmul(other)
    }

    /// `max(0, x)`.
    pub fn relu(&self) -> Tensor {
        Tensor {
            inner: self.inner.relu(),
        }
    }

    /// Propagate gradients from this scalar loss back to parameters.
    pub fn backward(&self) {
        self.inner.backward();
    }

    /// The same data with its graph link cut.
    pub fn detach(&self) -> Tensor {
        Tensor {
            inner: self.inner.detach(),
        }
    }

    /// Device: "cpu" or "cuda".
    pub fn device(&self) -> String {
        match self.inner.device() {
            Device::Cpu => "cpu".to_string(),
            Device::Cuda(_) => "cuda".to_string(),
        }
    }

    fn __repr__(&self) -> String {
        format!("Tensor(shape={:?})", self.inner.shape())
    }
}
