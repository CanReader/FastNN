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
    pub fn add(&self, other: &Tensor) -> PyResult<Tensor> {
        let inner = self.inner.try_add(&other.inner).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self + other` (broadcasting) — enables `a + b` syntax.
    pub fn __add__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.add(other)
    }

    /// `self - other` (broadcasting).
    pub fn sub(&self, other: &Tensor) -> PyResult<Tensor> {
        let inner = self.inner.try_sub(&other.inner).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self - other` (broadcasting) — enables `a - b` syntax.
    pub fn __sub__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.sub(other)
    }

    /// `self * other` element-wise (broadcasting).
    pub fn mul(&self, other: &Tensor) -> PyResult<Tensor> {
        let inner = self.inner.try_mul(&other.inner).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self * other` element-wise (broadcasting) — enables `a * b` syntax.
    pub fn __mul__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.mul(other)
    }

    /// `self / other` (broadcasting).
    pub fn div(&self, other: &Tensor) -> PyResult<Tensor> {
        let inner = self.inner.try_div(&other.inner).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self / other` (broadcasting) — enables `a / b` syntax.
    pub fn __truediv__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.div(other)
    }

    /// `self + s`.
    pub fn add_scalar(&self, s: f32) -> Tensor {
        Tensor {
            inner: self.inner.add_scalar(s),
        }
    }

    /// `self - s`.
    pub fn sub_scalar(&self, s: f32) -> Tensor {
        Tensor {
            inner: self.inner.sub_scalar(s),
        }
    }

    /// `self * s`.
    pub fn mul_scalar(&self, s: f32) -> Tensor {
        Tensor {
            inner: self.inner.mul_scalar(s),
        }
    }

    /// `self / s`.
    pub fn div_scalar(&self, s: f32) -> Tensor {
        Tensor {
            inner: self.inner.div_scalar(s),
        }
    }

    /// `-self`.
    pub fn neg(&self) -> Tensor {
        Tensor {
            inner: self.inner.neg(),
        }
    }

    /// `e^self`.
    pub fn exp(&self) -> Tensor {
        Tensor {
            inner: self.inner.exp(),
        }
    }

    /// Natural log.
    pub fn log(&self) -> Tensor {
        Tensor {
            inner: self.inner.log(),
        }
    }

    /// `√self`.
    pub fn sqrt(&self) -> Tensor {
        Tensor {
            inner: self.inner.sqrt(),
        }
    }

    /// `|self|`.
    pub fn abs(&self) -> Tensor {
        Tensor {
            inner: self.inner.abs(),
        }
    }

    /// `self` raised to a constant power.
    pub fn powf(&self, exponent: f32) -> Tensor {
        Tensor {
            inner: self.inner.powf(exponent),
        }
    }

    /// `self * self`.
    pub fn square(&self) -> Tensor {
        Tensor {
            inner: self.inner.square(),
        }
    }

    /// Clip every element into `[lo, hi]`.
    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor {
        Tensor {
            inner: self.inner.clamp(lo, hi),
        }
    }

    /// `max(0, x)`.
    pub fn relu(&self) -> Tensor {
        Tensor {
            inner: self.inner.relu(),
        }
    }

    /// `tanh(self)`.
    pub fn tanh(&self) -> Tensor {
        Tensor {
            inner: self.inner.tanh(),
        }
    }

    /// `sigmoid(self)`.
    pub fn sigmoid(&self) -> Tensor {
        Tensor {
            inner: self.inner.sigmoid(),
        }
    }

    /// GELU activation.
    pub fn gelu(&self) -> Tensor {
        Tensor {
            inner: self.inner.gelu(),
        }
    }

    /// SiLU (Swish) activation.
    pub fn silu(&self) -> Tensor {
        Tensor {
            inner: self.inner.silu(),
        }
    }

    /// Leaky ReLU with negative slope `alpha`.
    pub fn leaky_relu(&self, alpha: f32) -> Tensor {
        Tensor {
            inner: self.inner.leaky_relu(alpha),
        }
    }

    /// Softmax over the last dimension.
    pub fn softmax(&self) -> Tensor {
        Tensor {
            inner: self.inner.softmax(),
        }
    }

    /// Log-softmax over the last dimension.
    pub fn log_softmax(&self) -> Tensor {
        Tensor {
            inner: self.inner.log_softmax(),
        }
    }

    /// Sum of every element, as a `[1]` tensor.
    pub fn sum(&self) -> Tensor {
        Tensor {
            inner: self.inner.sum(),
        }
    }

    /// Mean of every element, as a `[1]` tensor.
    pub fn mean(&self) -> Tensor {
        Tensor {
            inner: self.inner.mean(),
        }
    }

    /// Standard deviation of every element, as a `[1]` tensor.
    pub fn std(&self) -> Tensor {
        Tensor {
            inner: self.inner.std(),
        }
    }

    /// Population variance of every element.
    pub fn variance(&self) -> f32 {
        self.inner.variance()
    }

    /// Product of every element, as a `[1]` tensor.
    pub fn prod(&self) -> Tensor {
        Tensor {
            inner: self.inner.prod(),
        }
    }

    /// Sum along `axis`.
    pub fn sum_axis(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "sum_axis: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.sum_axis(axis),
        })
    }

    /// Mean along `axis`.
    pub fn mean_axis(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "mean_axis: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.mean_axis(axis),
        })
    }

    /// Standard deviation along `axis`.
    pub fn std_axis(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "std_axis: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.std_axis(axis),
        })
    }

    /// Product along `axis`.
    pub fn prod_axis(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "prod_axis: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.prod_axis(axis),
        })
    }

    /// Cumulative sum along `axis`.
    pub fn cumsum(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "cumsum: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.cumsum(axis),
        })
    }

    /// Cumulative product along `axis`.
    pub fn cumprod(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "cumprod: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.cumprod(axis),
        })
    }

    /// Index of the largest element along `axis`.
    pub fn argmax(&self, axis: usize) -> PyResult<Vec<usize>> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "argmax: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(self.inner.argmax(axis))
    }

    /// Largest element.
    pub fn max(&self) -> f32 {
        self.inner.max()
    }

    /// Smallest element.
    pub fn min(&self) -> f32 {
        self.inner.min()
    }

    /// Swap the last two dimensions.
    pub fn transpose(&self) -> Tensor {
        Tensor {
            inner: self.inner.transpose(),
        }
    }

    /// Alias for [`transpose`](Tensor::transpose).
    pub fn t(&self) -> Tensor {
        self.transpose()
    }

    /// Same elements under a new shape. One dim may be `-1`.
    pub fn reshape(&self, dims: Vec<i64>) -> PyResult<Tensor> {
        let inner = self.inner.try_reshape(&dims).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// Collapse everything into one dimension.
    pub fn flatten(&self) -> Tensor {
        Tensor {
            inner: self.inner.flatten(),
        }
    }

    /// Insert a dimension of size 1 at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> PyResult<Tensor> {
        if axis > self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "unsqueeze: axis {axis} past shape {:?}",
                self.inner.shape()
            )));
        }
        Ok(Tensor {
            inner: self.inner.unsqueeze(axis),
        })
    }

    /// Drop the dimension at `axis`, which must have size 1.
    pub fn squeeze(&self, axis: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "squeeze: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        if self.inner.shape()[axis] != 1 {
            return Err(PyValueError::new_err(format!(
                "squeeze: axis {axis} has size {}, expected 1",
                self.inner.shape()[axis]
            )));
        }
        Ok(Tensor {
            inner: self.inner.squeeze(axis),
        })
    }

    /// A `len`-long slice of dimension `axis`, starting at `start`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> PyResult<Tensor> {
        if axis >= self.inner.ndim() {
            return Err(PyValueError::new_err(format!(
                "narrow: axis {axis} out of range for shape {:?}",
                self.inner.shape()
            )));
        }
        let dimension = self.inner.shape()[axis];
        let end = start
            .checked_add(len)
            .ok_or_else(|| PyValueError::new_err("narrow: start + len overflows"))?;
        if end > dimension {
            return Err(PyValueError::new_err(format!(
                "narrow: range {start}..{end} exceeds axis {axis} with size {dimension}"
            )));
        }
        Ok(Tensor {
            inner: self.inner.narrow(axis, start, len),
        })
    }

    /// Gather rows `ids` from a `[rows, cols]` table.
    pub fn index_select(&self, ids: Vec<usize>) -> PyResult<Tensor> {
        let inner = self.inner.try_index_select(&ids).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self @ other` (matmul).
    pub fn matmul(&self, other: &Tensor) -> PyResult<Tensor> {
        let inner = self.inner.try_matmul(&other.inner).map_err(value_error)?;
        Ok(Tensor { inner })
    }

    /// `self @ other` (matmul) — enables `a @ b` syntax.
    pub fn __matmul__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.matmul(other)
    }

    /// Join tensors along an existing dimension.
    #[staticmethod]
    pub fn cat(tensors: Vec<Tensor>, axis: usize) -> PyResult<Tensor> {
        if tensors.is_empty() {
            return Err(PyValueError::new_err("cat: needs at least one tensor"));
        }
        let reference = tensors[0].inner.shape();
        if axis >= reference.len() {
            return Err(PyValueError::new_err(format!(
                "cat: axis {axis} out of range for shape {reference:?}"
            )));
        }
        let device = tensors[0].inner.device().to_string();
        for (index, tensor) in tensors.iter().enumerate().skip(1) {
            let shape = tensor.inner.shape();
            if shape.len() != reference.len() {
                return Err(PyValueError::new_err(format!(
                    "cat: tensor {index} has rank {}, expected {}",
                    shape.len(),
                    reference.len()
                )));
            }
            if tensor.inner.device().to_string() != device {
                return Err(PyValueError::new_err(
                    "cat: all tensors must be on the same device",
                ));
            }
            if (0..shape.len()).any(|dim| dim != axis && shape[dim] != reference[dim]) {
                return Err(PyValueError::new_err(format!(
                    "cat: tensor {index} has incompatible shape {shape:?} for axis {axis} and reference {reference:?}"
                )));
            }
        }
        let parts: Vec<&RustTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(Tensor {
            inner: RustTensor::cat(&parts, axis),
        })
    }

    /// Join tensors along a new dimension inserted at `axis`.
    #[staticmethod]
    pub fn stack(tensors: Vec<Tensor>, axis: usize) -> PyResult<Tensor> {
        if tensors.is_empty() {
            return Err(PyValueError::new_err("stack: needs at least one tensor"));
        }
        let reference = tensors[0].inner.shape();
        if axis > reference.len() {
            return Err(PyValueError::new_err(format!(
                "stack: axis {axis} out of range for rank {}",
                reference.len()
            )));
        }
        let device = tensors[0].inner.device().to_string();
        for (index, tensor) in tensors.iter().enumerate().skip(1) {
            let shape = tensor.inner.shape();
            if shape != reference {
                return Err(PyValueError::new_err(format!(
                    "stack: tensor {index} has shape {shape:?}, expected {reference:?}"
                )));
            }
            if tensor.inner.device().to_string() != device {
                return Err(PyValueError::new_err(
                    "stack: all tensors must be on the same device",
                ));
            }
        }
        let parts: Vec<&RustTensor> = tensors.iter().map(|t| &t.inner).collect();
        Ok(Tensor {
            inner: RustTensor::stack(&parts, axis),
        })
    }

    /// Propagate gradients from this scalar loss back to parameters.
    pub fn backward(&self) -> PyResult<()> {
        if self.inner.numel() != 1 {
            return Err(PyValueError::new_err(format!(
                "Tensor::backward() needs a scalar loss, got shape {:?}",
                self.inner.shape()
            )));
        }
        self.inner.backward();
        Ok(())
    }

    /// The same data with its graph link cut.
    pub fn detach(&self) -> Tensor {
        Tensor {
            inner: self.inner.detach(),
        }
    }

    /// Device: "cpu" or "cuda:{i}".
    pub fn device(&self) -> String {
        self.inner.device().to_string()
    }

    /// Whether this tensor lives on a CUDA device.
    pub fn is_cuda(&self) -> bool {
        self.inner.device().is_cuda()
    }

    /// Move this tensor to `device` ("cpu" or "cuda:{i}").
    ///
    /// Returns an error if CUDA is requested but unavailable.
    pub fn to(&self, device: &str) -> PyResult<Tensor> {
        let dev = parse_device(device)?;
        Ok(Tensor {
            inner: self.inner.to(dev),
        })
    }

    /// Shorthand for `to("cuda")`. Panics without a GPU.
    pub fn cuda(&self) -> PyResult<Tensor> {
        self.to("cuda")
    }

    /// Shorthand for `to("cpu")`.
    pub fn cpu(&self) -> Tensor {
        Tensor {
            inner: self.inner.cpu(),
        }
    }

    fn __repr__(&self) -> String {
        format!("Tensor(shape={:?})", self.inner.shape())
    }
}

/// A shape or device mismatch from a `try_*` op, as a Python `ValueError`.
fn value_error(e: ::fastnn::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Parse a device string ("cpu" or "cuda[:i]") into a [`Device`].
pub(crate) fn parse_device(device: &str) -> PyResult<Device> {
    match device {
        "cpu" => Ok(Device::Cpu),
        s if s == "cuda" || s.starts_with("cuda:") => {
            let index: usize = s
                .strip_prefix("cuda:")
                .unwrap_or("0")
                .parse()
                .map_err(|_| {
                    PyValueError::new_err(format!("invalid CUDA device index: {device}"))
                })?;
            Device::cuda(index).map_err(|e| {
                PyValueError::new_err(format!("cannot move to CUDA device {index}: {e}"))
            })
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown device: {device} (expected 'cpu' or 'cuda[:i]')"
        ))),
    }
}
