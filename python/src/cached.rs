//! Arrays built once per result.

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

/// An array of a result's, built on first use and the same object after: a loop that reads
/// `evaluation.cost[i]` copies the result's data once, not once per read.
pub(crate) struct Cached<T>(PyOnceLock<Py<T>>);

impl<T> Default for Cached<T> {
    fn default() -> Self {
        Self(PyOnceLock::new())
    }
}

impl<T> Cached<T> {
    pub(crate) fn get<'py>(
        &self,
        py: Python<'py>,
        build: impl FnOnce() -> PyResult<Bound<'py, T>>,
    ) -> PyResult<Bound<'py, T>> {
        let built = self.0.get_or_try_init(py, || build().map(Bound::unbind))?;
        Ok(built.bind(py).clone())
    }
}
