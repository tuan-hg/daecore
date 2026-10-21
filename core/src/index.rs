use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::{PyTraverseError, PyVisit};
use serde::Deserialize;
use std::sync::Arc;
use std::{error::Error, io};
use tantivy::columnar::Column;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::schema::{
    FAST, INDEXED, IndexRecordOption, Schema, TantivyDocument, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{PreTokenizedString, Token};
use tantivy::{
    Index, IndexReader, IndexSettings, InvertedIndexReader, ReloadPolicy, Searcher, Term,
};

use crate::directory::SqlDirectory;
use crate::scoring;

pyo3::create_exception!(daecore_core, LexicalIndexError, PyRuntimeError);

pub fn invalid(message: &str) -> PyErr {
    LexicalIndexError::new_err(message.to_owned())
}

pub fn error(value: impl Error + 'static) -> PyErr {
    let mut current: Option<&(dyn Error + 'static)> = Some(&value);
    let mut corruption = false;
    while let Some(cause) = current {
        if let Some(original) = cause.downcast_ref::<PyErr>() {
            return Python::attach(|py| original.clone_ref(py));
        }
        current = if let Some(error) = cause.downcast_ref::<io::Error>() {
            corruption |= error.kind() == io::ErrorKind::InvalidData;
            error.get_ref().map(|inner| inner as &(dyn Error + 'static))
        } else if let Some(error) = cause.downcast_ref::<OpenReadError>() {
            match error {
                OpenReadError::IoError { io_error, .. } => Some(io_error.as_ref()),
                _ => {
                    corruption = true;
                    None
                }
            }
        } else if let Some(OpenWriteError::IoError { io_error, .. }) =
            cause.downcast_ref::<OpenWriteError>()
        {
            Some(io_error.as_ref())
        } else if let Some(DeleteError::IoError { io_error, .. }) =
            cause.downcast_ref::<DeleteError>()
        {
            Some(io_error.as_ref())
        } else if let Some(LockError::IoError(error)) = cause.downcast_ref::<LockError>() {
            Some(error.as_ref())
        } else if let Some(error) = cause.downcast_ref::<tantivy::TantivyError>() {
            match error {
                tantivy::TantivyError::IoError(error) => Some(error.as_ref()),
                tantivy::TantivyError::LockFailure(error, _) => Some(error),
                tantivy::TantivyError::DataCorruption(_)
                | tantivy::TantivyError::SchemaError(_)
                | tantivy::TantivyError::IncompatibleIndex(_) => {
                    corruption = true;
                    None
                }
                _ => error.source(),
            }
        } else {
            cause.source()
        };
    }
    if corruption {
        invalid(&value.to_string())
    } else {
        PyRuntimeError::new_err(value.to_string())
    }
}

fn schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_text_field(
        "content",
        TextOptions::default().set_indexing_options(
            TextFieldIndexing::default()
                .set_index_option(IndexRecordOption::WithFreqs)
                .set_fieldnorms(false),
        ),
    );
    builder.add_u64_field("atom", FAST | INDEXED);
    builder.add_u64_field("length", FAST);
    // A four-byte prefix settles almost every comparison. Collisions use the
    // full hash, preserving the order while keeping large readers bounded.
    builder.add_u64_field("hash_prefix32", FAST);
    builder.build()
}

#[derive(Deserialize)]
struct Document {
    atom: u64,
    hash: String,
    content: String,
    tokens: Vec<(String, usize, usize)>,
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

    fn apply(&self, py: Python<'_>, documents: &str, deleted: Vec<u64>) -> PyResult<()> {
        let directory = self.directory.as_ref().ok_or_else(|| invalid("lexical writer is closed"))?;
        apply(py, directory.clone(), documents, deleted, self.writer_bytes)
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

fn apply(
    py: Python<'_>,
    directory: SqlDirectory,
    documents: &str,
    deleted: Vec<u64>,
    writer_bytes: usize,
) -> PyResult<()> {
    let documents: Vec<Document> = serde_json::from_str(documents).map_err(error)?;
    let schema = schema();
    let content = schema.get_field("content").map_err(error)?;
    let atom = schema.get_field("atom").map_err(error)?;
    let length = schema.get_field("length").map_err(error)?;
    let hash = schema.get_field("hash_prefix32").map_err(error)?;
    let mut ready = Vec::with_capacity(documents.len());
    for input in documents {
        if input.hash.len() != 64
            || !input
                .hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(PyValueError::new_err("invalid canonical text hash"));
        }
        let mut doc = TantivyDocument::default();
        doc.add_u64(atom, input.atom);
        doc.add_u64(length, input.tokens.len() as u64);
        doc.add_u64(
            hash,
            u64::from_str_radix(&input.hash[..8], 16).map_err(error)?,
        );
        let mut tokens = Vec::with_capacity(input.tokens.len());
        for (position, (text, start, end)) in input.tokens.into_iter().enumerate() {
            if start > end || end > input.content.len() {
                return Err(PyValueError::new_err("invalid token offsets"));
            }
            tokens.push(Token {
                offset_from: start,
                offset_to: end,
                position,
                text,
                position_length: 1,
            });
        }
        doc.add_pre_tokenized_text(
            content,
            PreTokenizedString {
                text: input.content,
                tokens,
            },
        );
        ready.push(doc);
    }
    py.detach(move || {
        let index = if Index::exists(&directory).map_err(error)? {
            let index = Index::open(directory).map_err(error)?;
            if index.schema() != schema {
                return Err(invalid("lexical schema mismatch"));
            }
            index
        } else {
            Index::create(directory, schema, IndexSettings::default()).map_err(error)?
        };
        let mut writer = index
            .writer_with_num_threads(1, writer_bytes)
            .map_err(error)?;
        let changed = (|| -> tantivy::Result<()> {
            for id in deleted {
                writer.delete_term(Term::from_field_u64(atom, id));
            }
            for doc in ready {
                writer.add_document(doc)?;
            }
            writer.commit()?;
            Ok(())
        })();
        // Even on failure, every worker must finish before Python can roll the
        // transaction back or hand its connection to another operation.
        let drained = writer.wait_merging_threads();
        changed.map_err(error)?;
        drained.map_err(error)?;
        Ok(())
    })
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
}

#[pyclass]
pub struct Reader {
    state: Option<State>,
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
            if index.schema() != schema() {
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
            let content = index.schema().get_field("content").map_err(error)?;
            let fields = searcher
                .segment_readers()
                .iter()
                .map(|segment| {
                    let fast = segment.fast_fields();
                    Ok(Fields {
                        atom: fast.u64("atom")?,
                        length: fast.u64("length")?,
                        prefix: fast.u64("hash_prefix32")?,
                        inverted: segment.inverted_index(content)?,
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
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        // Bytes Tantivy retains beyond the page cache; cached pages report
        // separately so a cache bound can be reserved once.
        Ok(state.directory.uncached_bytes() + state.fields.len() * 4096 + 4096)
    }

    #[getter]
    fn cached_bytes(&self) -> PyResult<usize> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        Ok(state.directory.cached_bytes())
    }

    #[getter]
    fn cache_capacity(&self) -> PyResult<usize> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        Ok(state.directory.cache_capacity())
    }

    #[getter]
    fn peak_bytes(&self) -> PyResult<usize> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("lexical reader is closed"))?;
        Ok(state.directory.buffers.peak_bytes() + state.fields.len() * 4096 + 4096)
    }

    fn rank(
        &self,
        py: Python<'_>,
        forms: Vec<Vec<(String, u64)>>,
        average: f64,
        masks: Vec<(u64, Vec<u8>)>,
        block_rows: u64,
        limit: usize,
        watched: Vec<u64>,
    ) -> PyResult<Vec<Vec<(u64, f64, f64)>>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        py.detach(|| scoring::rank(state, forms, average, masks, block_rows, limit, watched))
    }

    fn matching(
        &self,
        py: Python<'_>,
        terms: Vec<String>,
        block_rows: u64,
    ) -> PyResult<Vec<(u64, Vec<u8>)>> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        py.detach(|| scoring::matching(state, terms, block_rows))
    }

    fn verify(&self, py: Python<'_>) -> PyResult<()> {
        let state = self
            .state
            .as_ref()
            .ok_or_else(|| invalid("lexical reader is closed"))?;
        py.detach(|| {
            let index = Index::open(state.directory.clone()).map_err(error)?;
            if !index.validate_checksum().map_err(error)?.is_empty() {
                return Err(invalid("lexical component checksum mismatch"));
            }
            let mut batch = Vec::with_capacity(1024);
            for (segment, fields) in state.searcher.segment_readers().iter().zip(&state.fields) {
                for doc in segment.doc_ids_alive() {
                    batch.push((
                        fields
                            .atom
                            .first(doc)
                            .ok_or_else(|| invalid("lexical atom identity is missing"))?,
                        fields
                            .length
                            .first(doc)
                            .ok_or_else(|| invalid("lexical length is missing"))?,
                        fields
                            .prefix
                            .first(doc)
                            .ok_or_else(|| invalid("lexical hash prefix is missing"))?,
                    ));
                    if batch.len() == 1024 {
                        Python::attach(|py| {
                            state
                                .directory
                                .io
                                .bind(py)
                                .call_method1("verify_documents", (&batch,))
                                .map(|_| ())
                        })?;
                        batch.clear();
                    }
                }
            }
            if !batch.is_empty() {
                Python::attach(|py| {
                    state
                        .directory
                        .io
                        .bind(py)
                        .call_method1("verify_documents", (&batch,))
                        .map(|_| ())
                })?;
            }
            Ok(())
        })
    }
}
