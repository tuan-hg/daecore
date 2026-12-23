//! The keyword index: writing passages into Tantivy, and opening it for search.
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::{error::Error, io};
use tantivy::columnar::Column;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, Schema, TantivyDocument, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{PreTokenizedString, Token};
use tantivy::{
    Index, IndexReader, IndexSettings, InvertedIndexReader, ReloadPolicy, Searcher, TantivyError, Term,
};

use crate::directory::SqlDirectory;
use crate::scoring;
use crate::segment::segments;
use crate::tokenizer::{Tokenizer, Tokens};

/// Documents that Python compares with its records in one call.
const VERIFY_BATCH: usize = 1024;

pyo3::create_exception!(daecore_core, LexicalIndexError, PyRuntimeError);

pub fn invalid(message: &str) -> PyErr {
    LexicalIndexError::new_err(message.to_owned())
}

type Cause<'a> = Option<&'a (dyn Error + 'static)>;

/// The Python error inside a failure, or one that tells a damaged index from any other failure.
pub fn error(value: impl Error + 'static) -> PyErr {
    let mut current: Cause = Some(&value);
    let mut damaged = false;
    while let Some(cause) = current {
        if let Some(original) = cause.downcast_ref::<PyErr>() {
            return Python::attach(|py| original.clone_ref(py));
        }
        let (inner, damage) = inside(cause);
        damaged |= damage;
        current = inner;
    }
    if damaged {
        invalid(&value.to_string())
    } else {
        PyRuntimeError::new_err(value.to_string())
    }
}

/// The failure inside `cause`, and whether `cause` itself means damage. Tantivy's
/// own errors do not all name the I/O error they hold as their source.
fn inside<'a>(cause: &'a (dyn Error + 'static)) -> (Cause<'a>, bool) {
    if let Some(error) = cause.downcast_ref::<io::Error>() {
        let inner = error.get_ref().map(|inner| inner as &(dyn Error + 'static));
        return (inner, error.kind() == io::ErrorKind::InvalidData);
    }
    if let Some(error) = cause.downcast_ref::<OpenReadError>() {
        return match error {
            OpenReadError::IoError { io_error, .. } => (Some(io_error.as_ref()), false),
            _ => (None, true),
        };
    }
    if let Some(error) = cause.downcast_ref::<TantivyError>() {
        return match error {
            TantivyError::IoError(error) => (Some(error.as_ref()), false),
            TantivyError::LockFailure(error, _) => (Some(error), false),
            TantivyError::DataCorruption(_) | TantivyError::SchemaError(_) | TantivyError::IncompatibleIndex(_) => {
                (None, true)
            }
            _ => (error.source(), false),
        };
    }
    (written(cause).or_else(|| cause.source()), false)
}

/// The I/O error of a failed write, delete or lock.
fn written<'a>(cause: &'a (dyn Error + 'static)) -> Cause<'a> {
    if let Some(OpenWriteError::IoError { io_error, .. }) = cause.downcast_ref::<OpenWriteError>() {
        return Some(io_error.as_ref());
    }
    if let Some(DeleteError::IoError { io_error, .. }) = cause.downcast_ref::<DeleteError>() {
        return Some(io_error.as_ref());
    }
    match cause.downcast_ref::<LockError>() {
        Some(LockError::IoError(error)) => Some(error.as_ref()),
        _ => None,
    }
}

struct Layout {
    schema: Schema,
    content: Field,
    atom: Field,
    length: Field,
    /// A four-byte prefix settles almost every comparison. Collisions use the
    /// full hash, preserving the order while keeping large readers bounded.
    prefix: Field,
}

fn layout() -> Layout {
    let mut builder = Schema::builder();
    let words = TextFieldIndexing::default().set_index_option(IndexRecordOption::WithFreqs).set_fieldnorms(false);
    let content = builder.add_text_field("content", TextOptions::default().set_indexing_options(words));
    let atom = builder.add_u64_field("atom", FAST | INDEXED);
    let length = builder.add_u64_field("length", FAST);
    let prefix = builder.add_u64_field("hash_prefix32", FAST);
    Layout { schema: builder.build(), content, atom, length, prefix }
}

/// A passage entering the index: its atom, the hash of its text, the text, and
/// its words where the caller cuts them by a rule of its own.
type Added = (u64, String, String, Option<Tokens>);
/// A passage leaving the index: its atom, its text and, as above, its words.
type Removed = (u64, String, Option<Tokens>);
/// The number of words in each added passage, and by how many passages each word's count changes, in word order.
type Changes = (Vec<usize>, Vec<(String, i64)>);

/// How many more or fewer passages hold each word.
#[derive(Default)]
struct Counts(HashMap<String, i64>);

impl Counts {
    fn change(&mut self, tokens: &Tokens, by: i64) {
        let words: HashSet<&str> = tokens.iter().map(|(word, ..)| word.as_str()).collect();
        for word in words {
            match self.0.get_mut(word) {
                Some(count) => *count += by,
                None => _ = self.0.insert(word.to_owned(), by),
            }
        }
    }

    fn sorted(self) -> Vec<(String, i64)> {
        let mut counts: Vec<_> = self.0.into_iter().filter(|(_, change)| *change != 0).collect();
        counts.sort_unstable();
        counts
    }
}

fn is_canonical_hash(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn document(layout: &Layout, atom: u64, hash: &str, text: String, words: Tokens) -> PyResult<TantivyDocument> {
    if !is_canonical_hash(hash) {
        return Err(PyValueError::new_err("invalid canonical text hash"));
    }
    if words.iter().any(|&(_, start, end)| start > end || end > text.len()) {
        return Err(PyValueError::new_err("invalid token offsets"));
    }
    let mut document = TantivyDocument::default();
    document.add_u64(layout.atom, atom);
    document.add_u64(layout.length, words.len() as u64);
    document.add_u64(layout.prefix, u64::from_str_radix(&hash[..8], 16).map_err(error)?);
    let tokens = words.into_iter().enumerate().map(|(position, (text, offset_from, offset_to))| Token {
        offset_from,
        offset_to,
        position,
        text,
        position_length: 1,
    });
    document.add_pre_tokenized_text(layout.content, PreTokenizedString { tokens: tokens.collect(), text });
    Ok(document)
}

/// One publication owns its directory cache across every bounded batch.
/// Native merge workers still drain before each apply returns to Python.
#[pyclass]
pub struct Writer {
    directory: Option<SqlDirectory>,
    writer_bytes: usize,
}

#[pymethods]
impl Writer {
    #[new]
    fn new(io: Py<PyAny>, writer_bytes: usize, cache_bytes: usize) -> PyResult<Self> {
        if writer_bytes < 15_000_000 {
            return Err(PyValueError::new_err("lexical writer budget is too small"));
        }
        Ok(Self { directory: Some(SqlDirectory::new(io, cache_bytes)), writer_bytes })
    }

    /// Move passages into and out of the index. Words are cut and counted here,
    /// so they never pass through Python one by one.
    fn apply(
        &self,
        py: Python<'_>,
        tokenizer: &Tokenizer,
        added: Vec<Added>,
        removed: Vec<Removed>,
    ) -> PyResult<Changes> {
        let directory = self.directory.as_ref().ok_or_else(|| invalid("lexical writer is closed"))?.clone();
        py.detach(|| {
            let layout = layout();
            let words = |text: &str, own: Option<Tokens>| own.map_or_else(|| tokenizer.split(text), Ok);
            let (mut documents, mut lengths) = (Vec::with_capacity(added.len()), Vec::with_capacity(added.len()));
            let mut counts = Counts::default();
            for (atom, hash, text, own) in added {
                let words = words(&text, own)?;
                counts.change(&words, 1);
                lengths.push(words.len());
                documents.push(document(&layout, atom, &hash, text, words)?);
            }
            let mut deleted = Vec::with_capacity(removed.len());
            for (atom, text, own) in removed {
                counts.change(&words(&text, own)?, -1);
                deleted.push(Term::from_field_u64(layout.atom, atom));
            }
            publish(&open_or_create(directory, layout.schema)?, self.writer_bytes, documents, deleted)?;
            Ok((lengths, counts.sorted()))
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(directory) = &self.directory {
            visit.call(directory.io.as_ref())?;
        }
        Ok(())
    }

    fn __clear__(&mut self) {
        self.directory = None;
    }
}

fn open_or_create(directory: SqlDirectory, schema: Schema) -> PyResult<Index> {
    if !Index::exists(&directory).map_err(error)? {
        return Index::create(directory, schema, IndexSettings::default()).map_err(error);
    }
    let index = Index::open(directory).map_err(error)?;
    if index.schema() != schema {
        return Err(invalid("lexical schema mismatch"));
    }
    Ok(index)
}

fn publish(index: &Index, writer_bytes: usize, documents: Vec<TantivyDocument>, deleted: Vec<Term>) -> PyResult<()> {
    let mut writer = index.writer_with_num_threads(1, writer_bytes).map_err(error)?;
    let changed = (|| -> tantivy::Result<()> {
        for atom in deleted {
            writer.delete_term(atom);
        }
        for document in documents {
            writer.add_document(document)?;
        }
        writer.commit()?;
        Ok(())
    })();
    // Even on failure, every worker must finish before Python can roll the
    // transaction back or hand its connection to another operation.
    let drained = writer.wait_merging_threads();
    changed.map_err(error)?;
    drained.map_err(error)
}

pub struct Fields {
    pub atom: Column<u64>,
    pub length: Column<u64>,
    pub prefix: Column<u64>,
    pub inverted: Arc<InvertedIndexReader>,
}

pub struct State {
    _reader: IndexReader,
    pub searcher: Searcher,
    pub fields: Vec<Fields>,
    pub directory: SqlDirectory,
}

impl State {
    pub fn full_hash(&self, atom: u64) -> PyResult<[u8; 32]> {
        let hash: Vec<u8> = Python::attach(|py| {
            self.directory
                .io
                .bind(py)
                .call_method1("hash", (atom,))?
                .extract()
        })?;
        hash.try_into()
            .map_err(|_| invalid("invalid canonical text hash"))
    }

    /// Let Python compare stored documents with its own records.
    fn verify(&self, documents: &[(u64, u64, u64)]) -> PyResult<()> {
        Python::attach(|py| self.directory.io.bind(py).call_method1("verify_documents", (documents,)).map(|_| ()))
    }
}

#[pyclass]
pub struct Reader {
    state: Option<State>,
}

impl Reader {
    fn open(&self) -> PyResult<&State> {
        self.state.as_ref().ok_or_else(|| invalid("lexical reader is closed"))
    }
}

#[pymethods]
impl Reader {
    #[new]
    fn new(
        py: Python<'_>,
        io: Py<PyAny>,
        expected_documents: u64,
        cache_bytes: usize,
    ) -> PyResult<Self> {
        py.detach(|| {
            let directory = SqlDirectory::new(io, cache_bytes);
            let index = Index::open(directory.clone()).map_err(error)?;
            let layout = layout();
            if index.schema() != layout.schema {
                return Err(invalid("lexical schema mismatch"));
            }
            let reader: IndexReader = index
                .reader_builder()
                .reload_policy(ReloadPolicy::Manual)
                .try_into()
                .map_err(error)?;
            let searcher = reader.searcher();
            if searcher.num_docs() != expected_documents {
                return Err(invalid("lexical document count mismatch"));
            }
            let fields = searcher
                .segment_readers()
                .iter()
                .map(|segment| {
                    let fast = segment.fast_fields();
                    Ok(Fields {
                        atom: fast.u64("atom")?,
                        length: fast.u64("length")?,
                        prefix: fast.u64("hash_prefix32")?,
                        inverted: segment.inverted_index(layout.content)?,
                    })
                })
                .collect::<tantivy::Result<Vec<_>>>()
                .map_err(error)?;
            Ok(Self {
                state: Some(State {
                    _reader: reader,
                    searcher,
                    fields,
                    directory,
                }),
            })
        })
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(state) = &self.state {
            visit.call(state.directory.io.as_ref())?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.state = None;
    }

    #[getter]
    fn resident_bytes(&self) -> PyResult<usize> {
        let state = self.open()?;
        // Bytes Tantivy retains beyond the page cache; cached pages report
        // separately so a cache bound can be reserved once.
        Ok(state.directory.uncached_bytes() + state.fields.len() * 4096 + 4096)
    }

    #[getter]
    fn cached_bytes(&self) -> PyResult<usize> {
        let state = self.open()?;
        Ok(state.directory.cached_bytes())
    }

    #[getter]
    fn cache_capacity(&self) -> PyResult<usize> {
        let state = self.open()?;
        Ok(state.directory.cache_capacity())
    }

    #[getter]
    fn peak_bytes(&self) -> PyResult<usize> {
        let state = self.open()?;
        Ok(state.directory.buffers.peak_bytes() + state.fields.len() * 4096 + 4096)
    }

    #[allow(clippy::too_many_arguments)] // Python's one call, by position.
    fn rank(
        &self,
        py: Python<'_>,
        forms: Vec<Vec<(String, u64)>>,
        average: f64,
        masks: Vec<(u64, Vec<u8>)>,
        block_rows: u64,
        limit: usize,
        watched: Vec<u64>,
    ) -> PyResult<Vec<Vec<scoring::Ranked>>> {
        let state = self.open()?;
        py.detach(|| scoring::rank(state, scoring::Search { forms, average, masks, block_rows, limit, watched }))
    }

    fn matching(
        &self,
        py: Python<'_>,
        terms: Vec<String>,
        block_rows: u64,
    ) -> PyResult<Vec<(u64, Vec<u8>)>> {
        let state = self.open()?;
        py.detach(|| scoring::matching(state, terms, block_rows))
    }

    fn verify(&self, py: Python<'_>) -> PyResult<()> {
        let state = self.open()?;
        py.detach(|| {
            let index = Index::open(state.directory.clone()).map_err(error)?;
            if !index.validate_checksum().map_err(error)?.is_empty() {
                return Err(invalid("lexical component checksum mismatch"));
            }
            let mut batch = Vec::with_capacity(VERIFY_BATCH);
            for segment in segments(state) {
                for doc in (0..segment.docs).filter(|&doc| segment.is_alive(doc)) {
                    batch.push((segment.atom(doc)?, segment.length(doc)?, segment.prefix(doc)?));
                    if batch.len() == VERIFY_BATCH {
                        state.verify(&batch)?;
                        batch.clear();
                    }
                }
            }
            if batch.is_empty() { Ok(()) } else { state.verify(&batch) }
        })
    }
}
