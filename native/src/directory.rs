//! Tantivy files live in the caller's SQLCipher transaction, never plaintext files.
//!
//! Python supplies bounded page I/O on its owned connection. Native workers are
//! drained before returning to Python, so rollback cannot race a late write.
use std::collections::HashSet;
use std::io::{self, Write};
use std::ops::{Deref, Range};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tantivy::HasLen;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, OwnedBytes, TerminatingWrite, WatchCallback,
    WatchHandle, WritePtr,
};

const PAGE_BYTES: usize = 65536;

fn io_error(error: impl std::fmt::Display) -> io::Error {
    io::Error::other(error.to_string())
}

fn callback_error(error: PyErr) -> io::Error {
    io::Error::other(error)
}

fn file_name(path: &Path) -> io::Result<String> {
    let mut parts = path.components();
    if !matches!(parts.next(), Some(Component::Normal(_))) || parts.next().is_some() {
        return Err(io_error("invalid lexical component name"));
    }
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| io_error("invalid lexical component encoding"))
}

#[derive(Default, Debug)]
pub struct Buffers {
    live: AtomicUsize,
    peak: AtomicUsize,
}

impl Buffers {
    pub fn bytes(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }
    pub fn peak_bytes(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }
    fn own(self: &Arc<Self>, value: Vec<u8>) -> OwnedBytes {
        let value = value.into_boxed_slice();
        let live = self.live.fetch_add(value.len(), Ordering::Relaxed) + value.len();
        self.peak.fetch_max(live, Ordering::Relaxed);
        OwnedBytes::new(TrackedBytes {
            value,
            accounting: self.clone(),
        })
    }
}

struct TrackedBytes {
    value: Box<[u8]>,
    accounting: Arc<Buffers>,
}
impl Deref for TrackedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.value
    }
}
// The boxed allocation never moves or mutates, including when this owner moves.
unsafe impl stable_deref_trait::StableDeref for TrackedBytes {}
impl Drop for TrackedBytes {
    fn drop(&mut self) {
        self.accounting
            .live
            .fetch_sub(self.value.len(), Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct SqlFile {
    io: Arc<Py<PyAny>>,
    name: String,
    length: usize,
    buffers: Arc<Buffers>,
}

impl HasLen for SqlFile {
    fn len(&self) -> usize {
        self.length
    }
}

impl FileHandle for SqlFile {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        if range.start > range.end || range.end > self.length {
            return Err(io_error("invalid lexical read range"));
        }
        let result = Python::attach(|py| -> PyResult<Vec<u8>> {
            self.io
                .bind(py)
                .call_method1("read", (&self.name, range.start, range.end))?
                .extract()
        })
        .map_err(callback_error)?;
        if result.len() != range.len() {
            return Err(io_error("incomplete lexical component"));
        }
        Ok(self.buffers.own(result))
    }
}

struct SqlWriter {
    io: Arc<Py<PyAny>>,
    name: String,
    length: usize,
    page: Vec<u8>,
}

impl SqlWriter {
    fn write_page(&mut self) -> io::Result<()> {
        if self.page.is_empty() {
            return Ok(());
        }
        Python::attach(|py| {
            self.io
                .bind(py)
                .call_method1(
                    "write",
                    (
                        &self.name,
                        self.length - self.page.len(),
                        PyBytes::new(py, &self.page),
                    ),
                )
                .map(|_| ())
        })
        .map_err(callback_error)?;
        self.page.clear();
        Ok(())
    }
}

impl Write for SqlWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let mut rest = data;
        while !rest.is_empty() {
            let size = rest.len().min(PAGE_BYTES - self.page.len());
            self.page.extend_from_slice(&rest[..size]);
            self.length += size;
            rest = &rest[size..];
            if self.page.len() == PAGE_BYTES {
                self.write_page()?;
            }
        }
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.write_page()
    }
}

impl TerminatingWrite for SqlWriter {
    fn terminate_ref(&mut self, _: tantivy::directory::AntiCallToken) -> io::Result<()> {
        self.write_page()?;
        Python::attach(|py| {
            self.io
                .bind(py)
                .call_method1("finish", (&self.name, self.length))
                .map(|_| ())
        })
        .map_err(callback_error)
    }
}

#[derive(Default, Debug)]
struct Locks {
    held: Mutex<HashSet<String>>,
    released: Condvar,
}

struct HeldLock {
    locks: Arc<Locks>,
    name: String,
}
impl Drop for HeldLock {
    fn drop(&mut self) {
        if let Ok(mut held) = self.locks.held.lock() {
            held.remove(&self.name);
            self.locks.released.notify_all();
        }
    }
}

#[derive(Clone, Debug)]
pub struct SqlDirectory {
    pub io: Arc<Py<PyAny>>,
    locks: Arc<Locks>,
    pub buffers: Arc<Buffers>,
}

impl SqlDirectory {
    pub fn new(io: Py<PyAny>) -> Self {
        Self {
            io: Arc::new(io),
            locks: Arc::default(),
            buffers: Arc::default(),
        }
    }
}

impl Directory for SqlDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        let name = file_name(path).map_err(|e| OpenReadError::wrap_io_error(e, path.into()))?;
        let size: Option<usize> =
            Python::attach(|py| self.io.bind(py).call_method1("size", (&name,))?.extract())
                .map_err(|e: PyErr| OpenReadError::wrap_io_error(callback_error(e), path.into()))?;
        let length = size.ok_or_else(|| OpenReadError::FileDoesNotExist(path.into()))?;
        Ok(Arc::new(SqlFile {
            io: self.io.clone(),
            name,
            length,
            buffers: self.buffers.clone(),
        }))
    }

    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        let file = self.get_file_handle(path)?;
        file.read_bytes(0..file.len())
            .map(|value| value.to_vec())
            .map_err(|e| OpenReadError::wrap_io_error(e, path.into()))
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        match self.get_file_handle(path) {
            Ok(_) => Ok(true),
            Err(OpenReadError::FileDoesNotExist(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        let result = file_name(path).and_then(|name| {
            Python::attach(|py| self.io.bind(py).call_method1("delete", (name,)).map(|_| ()))
                .map_err(callback_error)
        });
        result.map_err(|e| DeleteError::IoError {
            io_error: Arc::new(e),
            filepath: path.into(),
        })
    }

    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        let name = file_name(path).map_err(|e| OpenWriteError::wrap_io_error(e, path.into()))?;
        Python::attach(|py| {
            self.io
                .bind(py)
                .call_method1("create", (&name,))
                .map(|_| ())
        })
        .map_err(|e| OpenWriteError::wrap_io_error(callback_error(e), path.into()))?;
        Ok(io::BufWriter::new(Box::new(SqlWriter {
            io: self.io.clone(),
            name,
            length: 0,
            page: Vec::with_capacity(PAGE_BYTES),
        })))
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let name = file_name(path)?;
        Python::attach(|py| {
            self.io
                .bind(py)
                .call_method1("replace", (name, PyBytes::new(py, data)))
                .map(|_| ())
        })
        .map_err(callback_error)
    }

    // SQLite's outer transaction owns durability and cross-process exclusion.
    fn sync_directory(&self) -> io::Result<()> {
        Ok(())
    }

    fn acquire_lock(&self, lock: &Lock) -> Result<DirectoryLock, LockError> {
        let name = lock.filepath.to_string_lossy().into_owned();
        let mut held = self
            .locks
            .held
            .lock()
            .map_err(|e| LockError::IoError(io_error(e).into()))?;
        while held.contains(&name) {
            if !lock.is_blocking {
                return Err(LockError::LockBusy);
            }
            held = self
                .locks
                .released
                .wait(held)
                .map_err(|e| LockError::IoError(io_error(e).into()))?;
        }
        held.insert(name.clone());
        Ok(DirectoryLock::from(Box::new(HeldLock {
            locks: self.locks.clone(),
            name,
        })))
    }

    fn watch(&self, _: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(WatchHandle::empty())
    }
}
