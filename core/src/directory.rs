//! Tantivy files live in the caller's SQLCipher transaction, never plaintext files.
//!
//! Python supplies bounded page I/O on its owned connection. Native workers are
//! drained before returning to Python, so rollback cannot race a late write.
//! Decrypted pages stay in a bounded native cache, so the small reads of a
//! term lookup or a merge do not each cross into Python.
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::io::{self, Write};
use std::ops::{Deref, Range};
use std::path::{Component, Path};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tantivy::HasLen;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, OwnedBytes, TerminatingWrite, WatchCallback,
    WatchHandle, WritePtr,
};

const PAGE_BYTES: usize = 65536;
/// The widest read kept in the page cache; wider reads go straight to Python.
const CACHED_READ_PAGES: usize = 4;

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

/// Decrypted pages in native memory, least recently used out first. A page
/// stays valid until its component is written to, deleted or replaced; the
/// tail page of a component still being written changes with every append,
/// so a write drops that component's pages. File ids are never reused and a
/// page is kept only under the component's live id, so a handle opened
/// before a drop can neither see pages of a later namesake nor put its own
/// pages back after the drop.
#[derive(Default)]
struct Pages {
    capacity: usize,
    bytes: usize,
    tick: u64,
    next_file: u32,
    files: HashMap<String, u32>,
    entries: HashMap<(u32, usize), (OwnedBytes, u64)>,
    order: BTreeMap<u64, (u32, usize)>,
}

impl Pages {
    fn file(&mut self, name: &str) -> u32 {
        if let Some(&file) = self.files.get(name) {
            return file;
        }
        let file = self.next_file;
        self.next_file += 1;
        self.files.insert(name.to_owned(), file);
        file
    }

    fn get(&mut self, key: (u32, usize)) -> Option<OwnedBytes> {
        let entry = self.entries.get_mut(&key)?;
        self.order.remove(&entry.1);
        self.tick += 1;
        entry.1 = self.tick;
        self.order.insert(self.tick, key);
        Some(entry.0.clone())
    }

    /// Keeps a page only for the component's live handle id: a handle that
    /// outlived a write, delete or replace of its component never repopulates
    /// the cache, so a fetch that raced such a change cannot leave stale bytes
    /// behind, whichever of the fetch and the drop finished first.
    fn insert(&mut self, name: &str, key: (u32, usize), page: OwnedBytes) {
        if self.files.get(name) != Some(&key.0)
            || page.len() > self.capacity
            || self.entries.contains_key(&key)
        {
            return;
        }
        while self.bytes + page.len() > self.capacity {
            let Some((_, oldest)) = self.order.pop_first() else {
                break;
            };
            if let Some((evicted, _)) = self.entries.remove(&oldest) {
                self.bytes -= evicted.len();
            }
        }
        self.tick += 1;
        self.bytes += page.len();
        self.entries.insert(key, (page, self.tick));
        self.order.insert(self.tick, key);
    }

    fn forget(&mut self, name: &str) {
        let Some(file) = self.files.remove(name) else {
            return;
        };
        let stale: Vec<_> = self
            .entries
            .keys()
            .filter(|key| key.0 == file)
            .copied()
            .collect();
        for key in stale {
            if let Some((page, tick)) = self.entries.remove(&key) {
                self.bytes -= page.len();
                self.order.remove(&tick);
            }
        }
    }
}

impl fmt::Debug for Pages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pages")
            .field("capacity", &self.capacity)
            .field("bytes", &self.bytes)
            .field("entries", &self.entries.len())
            .finish()
    }
}

fn lock(pages: &Mutex<Pages>) -> MutexGuard<'_, Pages> {
    pages.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Debug)]
struct SqlFile {
    io: Arc<Py<PyAny>>,
    name: String,
    file: u32,
    length: usize,
    buffers: Arc<Buffers>,
    pages: Arc<Mutex<Pages>>,
}

impl SqlFile {
    /// One read through Python, never cached. The cache lock is not held
    /// here: a thread waiting for the interpreter must not block a thread
    /// that holds the interpreter and wants the lock.
    fn fetch(&self, range: Range<usize>) -> io::Result<Vec<u8>> {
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
        Ok(result)
    }

    /// The pages `first..=last`, fetching each run of missing pages in one
    /// read so Python batches their shared-payload lookups.
    fn pages(&self, first: usize, last: usize) -> io::Result<Vec<OwnedBytes>> {
        let mut found: Vec<Option<OwnedBytes>> = {
            let mut pages = lock(&self.pages);
            (first..=last)
                .map(|page| pages.get((self.file, page)))
                .collect()
        };
        let mut page = first;
        while page <= last {
            if found[page - first].is_some() {
                page += 1;
                continue;
            }
            let run = page;
            while page <= last && found[page - first].is_none() {
                page += 1;
            }
            let data = self.fetch(run * PAGE_BYTES..(page * PAGE_BYTES).min(self.length))?;
            let mut pages = lock(&self.pages);
            // Each page owns its bytes, one memcpy per page on a miss: the
            // cache frees pages singly, which slices of the fetched run
            // could not offer, since the run would stay allocated until
            // its last page left.
            for (offset, chunk) in data.chunks(PAGE_BYTES).enumerate() {
                let owned = self.buffers.own(chunk.to_vec());
                pages.insert(&self.name, (self.file, run + offset), owned.clone());
                found[run + offset - first] = Some(owned);
            }
        }
        found
            .into_iter()
            .map(|page| page.ok_or_else(|| io_error("incomplete lexical component")))
            .collect()
    }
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
        if range.is_empty() {
            return Ok(OwnedBytes::empty());
        }
        let (first, last) = (range.start / PAGE_BYTES, (range.end - 1) / PAGE_BYTES);
        // A wide read is a whole component Tantivy retains itself or a run it
        // scans once; caching its pages would hold the bytes twice and evict
        // the small dictionary and posting pages the cache exists for.
        let span = last - first + 1;
        if span > CACHED_READ_PAGES || span * PAGE_BYTES > lock(&self.pages).capacity {
            return Ok(self.buffers.own(self.fetch(range)?));
        }
        let pages = self.pages(first, last)?;
        let base = first * PAGE_BYTES;
        if first == last {
            if pages[0].len() < range.end - base {
                return Err(io_error("incomplete lexical component"));
            }
            return Ok(pages[0].slice(range.start - base..range.end - base));
        }
        let mut joined = Vec::with_capacity(range.len());
        for (offset, page) in pages.iter().enumerate() {
            let start = base + offset * PAGE_BYTES;
            let from = range.start.saturating_sub(start);
            let to = (range.end - start).min(page.len());
            joined.extend_from_slice(&page[from..to]);
        }
        if joined.len() != range.len() {
            return Err(io_error("incomplete lexical component"));
        }
        Ok(self.buffers.own(joined))
    }
}

struct SqlWriter {
    io: Arc<Py<PyAny>>,
    name: String,
    length: usize,
    page: Vec<u8>,
    pages: Arc<Mutex<Pages>>,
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
        // The component's tail changed under any reader that saw it early.
        lock(&self.pages).forget(&self.name);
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
    pages: Arc<Mutex<Pages>>,
}

impl SqlDirectory {
    /// `cache_bytes` bounds the decrypted pages this directory keeps native.
    pub fn new(io: Py<PyAny>, cache_bytes: usize) -> Self {
        Self {
            io: Arc::new(io),
            locks: Arc::default(),
            buffers: Arc::default(),
            pages: Arc::new(Mutex::new(Pages {
                capacity: cache_bytes,
                ..Pages::default()
            })),
        }
    }

    pub fn cached_bytes(&self) -> usize {
        lock(&self.pages).bytes
    }

    /// Bytes held outside the page cache. Both figures are taken under the
    /// page lock, so a page inserted or evicted between them cannot make the
    /// cached share exceed the total.
    pub fn uncached_bytes(&self) -> usize {
        let pages = lock(&self.pages);
        self.buffers.bytes().saturating_sub(pages.bytes)
    }

    pub fn cache_capacity(&self) -> usize {
        lock(&self.pages).capacity
    }

    fn open(&self, path: &Path) -> Result<SqlFile, OpenReadError> {
        let name = file_name(path).map_err(|e| OpenReadError::wrap_io_error(e, path.into()))?;
        let size: Option<usize> =
            Python::attach(|py| self.io.bind(py).call_method1("size", (&name,))?.extract())
                .map_err(|e: PyErr| OpenReadError::wrap_io_error(callback_error(e), path.into()))?;
        let length = size.ok_or_else(|| OpenReadError::FileDoesNotExist(path.into()))?;
        let file = lock(&self.pages).file(&name);
        Ok(SqlFile {
            io: self.io.clone(),
            name,
            file,
            length,
            buffers: self.buffers.clone(),
            pages: self.pages.clone(),
        })
    }
}

impl Directory for SqlDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        Ok(Arc::new(self.open(path)?))
    }

    // Atomic files are rewritten under their own names, so they bypass the
    // page cache.
    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        let file = self.open(path)?;
        file.fetch(0..file.length)
            .map_err(|e| OpenReadError::wrap_io_error(e, path.into()))
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        match self.open(path) {
            Ok(_) => Ok(true),
            Err(OpenReadError::FileDoesNotExist(_)) => Ok(false),
            Err(e) => Err(e),
        }
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        let result = file_name(path).and_then(|name| {
            Python::attach(|py| self.io.bind(py).call_method1("delete", (&name,)).map(|_| ()))
                .map_err(callback_error)?;
            lock(&self.pages).forget(&name);
            Ok(())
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
            pages: self.pages.clone(),
        })))
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let name = file_name(path)?;
        Python::attach(|py| {
            self.io
                .bind(py)
                .call_method1("replace", (&name, PyBytes::new(py, data)))
                .map(|_| ())
        })
        .map_err(callback_error)?;
        lock(&self.pages).forget(&name);
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    fn page(fill: u8, len: usize) -> OwnedBytes {
        OwnedBytes::new(vec![fill; len])
    }

    #[test]
    fn pages_evict_least_recently_used_within_the_bound() {
        let mut pages = Pages {
            capacity: 3 * PAGE_BYTES,
            ..Pages::default()
        };
        let file = pages.file("segment.idx");
        for index in 0..3 {
            pages.insert("segment.idx", (file, index), page(index as u8, PAGE_BYTES));
        }
        assert!(pages.get((file, 0)).is_some(), "touching keeps the oldest page live");
        pages.insert("segment.idx", (file, 3), page(3, PAGE_BYTES));
        assert!(pages.get((file, 1)).is_none(), "the untouched page left first");
        assert!(pages.get((file, 0)).is_some() && pages.get((file, 3)).is_some());
        assert_eq!(pages.bytes, 3 * PAGE_BYTES);
        pages.insert("segment.idx", (file, 4), page(4, 4 * PAGE_BYTES));
        assert_eq!(pages.bytes, 3 * PAGE_BYTES, "a page wider than the bound is not kept");
        pages.forget("segment.idx");
        assert_eq!((pages.bytes, pages.entries.len(), pages.order.len()), (0, 0, 0));
        assert!(pages.files.is_empty(), "a forgotten component leaves no name behind");
        pages.insert("segment.idx", (file, 0), page(0, PAGE_BYTES));
        assert!(pages.entries.is_empty(), "a handle that outlived the drop never repopulates the cache");
        let namesake = pages.file("segment.idx");
        assert_ne!(namesake, file, "a namesake opened later gets a fresh id");
        pages.insert("segment.idx", (file, 0), page(0, PAGE_BYTES));
        pages.insert("segment.idx", (namesake, 0), page(0, PAGE_BYTES));
        assert!(pages.get((namesake, 0)).is_some() && pages.get((file, 0)).is_none());
        assert_eq!(pages.bytes, PAGE_BYTES, "only the live handle's page is held");
    }
}
