use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyBaseException, PyException};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use resin_core::resources::paged_kv::{
    PrefixKey, PrefixStorage, PrefixStorageGroup, PrefixStorageOperation, StorageOp,
};

/// Provider exceptions the Engine raises once its native call returns.
#[derive(Debug, Default)]
pub(crate) struct Reported {
    /// The first failure not yet raised. The core reports only the first
    /// failure of a poll; every failure is logged.
    pub(crate) failure: Option<PyErr>,
    /// A `BaseException` that is not an `Exception`, raised in either error mode.
    pub(crate) interrupt: Option<PyErr>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StorageFailures(Arc<Mutex<Reported>>);
impl StorageFailures {
    fn failed(&self, py: Python<'_>, error: PyErr) -> String {
        let logged = PyModule::import(py, "resin._cache_storage")
            .and_then(|module| module.getattr("_log_failure"))
            .and_then(|log| log.call1((error.value(py),)));
        if let Err(logging) = logged {
            logging.write_unraisable(py, None);
        }
        let message = error.to_string();
        let mut reported = self.0.lock().unwrap();
        if !error.is_instance_of::<PyException>(py) {
            reported
                .interrupt
                .get_or_insert_with(|| error.clone_ref(py));
        }
        reported.failure.get_or_insert(error);
        message
    }
    fn interrupted(&self, error: PyErr) {
        self.0.lock().unwrap().interrupt.get_or_insert(error);
    }
    pub(crate) fn take(&self) -> Reported {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
    pub(crate) fn take_failure(&self) -> Option<PyErr> {
        self.0.lock().unwrap().failure.take()
    }
}

#[derive(Debug)]
pub(crate) struct PythonPrefixStorage {
    adapter: Py<PyAny>,
    failures: StorageFailures,
}
#[derive(Debug)]
enum State {
    /// The adapter's operation, polled until it finishes.
    Accepted(Py<PyAny>),
    /// The submission raised an `Exception`, so it accepted no buffers.
    Rejected(PyErr),
    /// An interrupted lookup submission; lookups hold no buffers.
    Missed,
    /// An interrupted transfer submission: buffer access can never be shown to
    /// have finished, so its pages stay retained.
    Unknown,
}
#[derive(Debug)]
struct Operation {
    state: State,
    lookup: bool,
    failures: StorageFailures,
}
impl PrefixStorageOperation for Operation {
    fn poll(&mut self, wait: bool) -> Option<Result<u32, String>> {
        Python::try_attach(|py| match &self.state {
            State::Accepted(operation) => match operation.bind(py).call_method1("poll", (wait,)) {
                // A finished operation returns its exception rather than raising it.
                Ok(result) if result.is_instance_of::<PyBaseException>() => {
                    Some(Err(self.failures.failed(py, PyErr::from_value(result))))
                }
                Ok(result) => match result.extract::<Option<u32>>() {
                    Ok(result) => result.map(Ok),
                    Err(error) => Some(Err(self.failures.failed(py, error))),
                },
                // The poll itself was interrupted: a lookup misses, a transfer
                // stays pending until its operation finishes.
                Err(error) => {
                    self.failures.interrupted(error);
                    self.lookup.then_some(Ok(0))
                }
            },
            State::Rejected(error) => Some(Err(self.failures.failed(py, error.clone_ref(py)))),
            State::Missed => Some(Ok(0)),
            State::Unknown => None,
        })
        .flatten()
    }
}
impl PythonPrefixStorage {
    pub(crate) fn new(adapter: Py<PyAny>, failures: StorageFailures) -> Self {
        Self { adapter, failures }
    }
    fn wrap(
        &self,
        py: Python<'_>,
        submitted: PyResult<Bound<'_, PyAny>>,
        lookup: bool,
    ) -> StorageOp {
        let state = match submitted {
            Ok(operation) => State::Accepted(operation.unbind()),
            Err(error) if error.is_instance_of::<PyException>(py) => State::Rejected(error),
            Err(error) => {
                self.failures.interrupted(error);
                if lookup {
                    State::Missed
                } else {
                    State::Unknown
                }
            }
        };
        Box::new(Operation {
            state,
            lookup,
            failures: self.failures.clone(),
        })
    }
}
impl PrefixStorage for PythonPrefixStorage {
    fn lookup(&mut self, key: &PrefixKey<'_>, checkpoint_alignment: u32) -> StorageOp {
        Python::attach(|py| {
            self.wrap(
                py,
                self.adapter
                    .bind(py)
                    .call_method1("lookup", (key.parts(), checkpoint_alignment)),
                true,
            )
        })
    }
    fn transfer(
        &mut self,
        key: &PrefixKey<'_>,
        groups: &[PrefixStorageGroup],
        load: bool,
    ) -> StorageOp {
        Python::attach(|py| {
            self.wrap(
                py,
                self.adapter
                    .bind(py)
                    .call_method1("transfer", (key.parts(), groups, load)),
                false,
            )
        })
    }
    fn wants_eviction_hints(&self) -> bool {
        Python::attach(|py| {
            let adapter = self.adapter.bind(py);
            adapter.hasattr("wants_eviction_hints").unwrap_or(false)
                && adapter
                    .call_method0("wants_eviction_hints")
                    .and_then(|wants| wants.is_truthy())
                    .unwrap_or(false)
        })
    }
    fn evicted(&mut self, namespaced: bool, digest: &[u8; 32]) {
        Python::attach(|py| {
            let hinted = self
                .adapter
                .bind(py)
                .call_method1("evicted", (namespaced, PyBytes::new(py, digest)));
            // A hint never fails serving: an `Exception` is logged, an interrupt is raised once the call returns.
            if let Err(error) = hinted {
                if error.is_instance_of::<PyException>(py) {
                    let logged = PyModule::import(py, "resin._cache_storage")
                        .and_then(|module| module.getattr("_log_failure"))
                        .and_then(|log| log.call1((error.value(py),)));
                    if let Err(logging) = logged {
                        logging.write_unraisable(py, None);
                    }
                } else {
                    self.failures.interrupted(error);
                }
            }
        })
    }
}
