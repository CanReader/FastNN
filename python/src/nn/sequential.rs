//! Sequential — chains layers in order.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;

/// Runs its layers in order.
#[pyclass]
pub struct Sequential {
    pub(crate) layers: Vec<Py<PyAny>>,
}

impl Default for Sequential {
    fn default() -> Self {
        Self::new()
    }
}

impl Sequential {
    /// Call `method` on every layer that has it.
    fn call_if_present(&self, py: Python, method: &str) -> PyResult<()> {
        for layer in &self.layers {
            let layer = layer.bind(py);
            if layer.hasattr(method)? {
                layer.call_method0(method)?;
            }
        }
        Ok(())
    }
}

#[pymethods]
impl Sequential {
    #[new]
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Append a layer (must have `.forward(tensor)` and `.parameters()`).
    pub fn add(&mut self, layer: Py<PyAny>) {
        self.layers.push(layer);
    }

    /// Forward through every layer in order.
    pub fn forward(&self, x: &Tensor, py: Python) -> PyResult<Tensor> {
        let mut out = x.inner.clone();
        for layer in &self.layers {
            let result: Tensor = layer
                .call_method1(py, "forward", (Tensor { inner: out.clone() },))?
                .extract(py)?;
            out = result.inner;
        }
        Ok(Tensor { inner: out })
    }

    /// All learnable parameters from every layer.
    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        let mut params = Vec::new();
        for layer in &self.layers {
            let layer_params: Vec<Py<Param>> = layer.call_method0(py, "parameters")?.extract(py)?;
            params.extend(layer_params);
        }
        Ok(params)
    }

    /// Named parameters from every layer, like `"0.weight"`, `"0.bias"`, …
    pub fn named_parameters(&self, py: Python) -> PyResult<Vec<(String, Py<Param>)>> {
        let mut named = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let bound = layer.bind(py);
            if bound.hasattr("named_parameters")? {
                let layer_params: Vec<(String, Py<Param>)> =
                    bound.call_method0("named_parameters")?.extract()?;
                for (name, p) in layer_params {
                    named.push((format!("{i}.{name}"), p));
                }
            } else {
                // Compatibility for user-defined Python layers that only expose
                // parameters(), preserving the previous numeric naming scheme.
                let layer_params: Vec<Py<Param>> = bound.call_method0("parameters")?.extract()?;
                for (j, p) in layer_params.into_iter().enumerate() {
                    named.push((format!("{i}.{j}"), p));
                }
            }
        }
        Ok(named)
    }

    /// Persistent buffers from layers that expose named_buffers().
    pub fn named_buffers(&self, py: Python) -> PyResult<Vec<(String, Tensor)>> {
        let mut named = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let bound = layer.bind(py);
            if bound.hasattr("named_buffers")? {
                let buffers: Vec<(String, Tensor)> =
                    bound.call_method0("named_buffers")?.extract()?;
                for (name, tensor) in buffers {
                    named.push((format!("{i}.{name}"), tensor));
                }
            }
        }
        Ok(named)
    }

    /// Restore a persistent buffer exposed by a child layer.
    pub fn set_named_buffer(&self, py: Python, name: &str, tensor: &Tensor) -> PyResult<()> {
        let (layer_index, buffer_name) = name.split_once('.').ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid buffer name '{name}'"))
        })?;
        let index: usize = layer_index.parse().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid layer index in '{name}'"))
        })?;
        let layer = self.layers.get(index).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("no layer {index} in Sequential"))
        })?;
        layer.call_method1(py, "set_named_buffer", (buffer_name, tensor.clone()))?;
        Ok(())
    }

    /// Training mode (calls .train() on each layer if present).
    pub fn train(&self, py: Python) -> PyResult<()> {
        self.call_if_present(py, "train")
    }

    /// Inference mode (calls .eval() on each layer if present).
    pub fn eval(&self, py: Python) -> PyResult<()> {
        self.call_if_present(py, "eval")
    }

    /// Move every layer's parameters to `device` ("cpu" or "cuda:{i}").
    ///
    /// Returns an error if CUDA is requested but unavailable.
    pub fn to(&self, device: &str, py: Python) -> PyResult<()> {
        for layer in &self.layers {
            let _: Py<PyAny> = layer.call_method1(py, "to", (device,))?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the sequence contains no layers.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    fn __repr__(&self) -> String {
        format!("Sequential({} layers)", self.layers.len())
    }
}
