//! One segment of the index: its columns, and which documents are still alive.
use pyo3::PyResult;
use tantivy::DocId;
use tantivy::fastfield::AliveBitSet;

use crate::index::{Fields, State, invalid};

pub struct Segment<'a> {
    pub fields: &'a Fields,
    pub docs: DocId,
    alive: Option<&'a AliveBitSet>,
}

pub fn segments(state: &State) -> impl Iterator<Item = Segment<'_>> {
    state.searcher.segment_readers().iter().zip(&state.fields).map(|(reader, fields)| Segment {
        fields,
        docs: reader.max_doc(),
        alive: reader.alive_bitset(),
    })
}

impl Segment<'_> {
    #[inline]
    pub fn is_alive(&self, doc: DocId) -> bool {
        self.alive.is_none_or(|alive| alive.is_alive(doc))
    }

    pub fn atom(&self, doc: DocId) -> PyResult<u64> {
        self.fields.atom.first(doc).ok_or_else(|| invalid("lexical atom identity is missing"))
    }

    pub fn length(&self, doc: DocId) -> PyResult<u64> {
        self.fields.length.first(doc).ok_or_else(|| invalid("lexical length is missing"))
    }

    pub fn prefix(&self, doc: DocId) -> PyResult<u64> {
        self.fields.prefix.first(doc).ok_or_else(|| invalid("lexical hash prefix is missing"))
    }
}
