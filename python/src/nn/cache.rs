//! KvCache and StackCache — cached keys/values for incremental decoding.

use pyo3::prelude::*;

use ::fastnn::nn::cache::{KvCache as RustKvCache, StackCache as RustStackCache};

/// One attention layer's cached keys and values.
#[pyclass]
pub struct KvCache {
    pub(crate) inner: RustKvCache,
}

impl Default for KvCache {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl KvCache {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: RustKvCache::new(),
        }
    }

    /// How many positions are cached.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Forget everything, ready for a new sequence.
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    fn __repr__(&self) -> String {
        format!("KvCache(len={})", self.len())
    }
}

/// One KvCache per block of a TransformerStack.
#[pyclass]
pub struct StackCache {
    pub(crate) inner: RustStackCache,
}

#[pymethods]
impl StackCache {
    #[new]
    pub fn new(layers: usize) -> Self {
        Self {
            inner: RustStackCache::new(layers),
        }
    }

    /// How many positions are cached.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Forget everything, ready for a new sequence.
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    fn __repr__(&self) -> String {
        format!("StackCache(len={})", self.len())
    }
}
