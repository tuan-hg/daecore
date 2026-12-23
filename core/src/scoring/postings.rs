//! One word's postings within one segment, read a block at a time.
use pyo3::PyResult;
use tantivy::postings::BlockSegmentPostings;
use tantivy::schema::IndexRecordOption;
use tantivy::{DocId, Term};

use crate::segment::Segment;
use super::terms::Terms;
use crate::index::{error, invalid};

/// Postings a scan visits for the cost of one seek. A stream seeks to each
/// candidate only while the postings it would otherwise scan outnumber the
/// candidates by more than this; either route yields the same contributions.
const SEEK_COST: u64 = 16;

/// `cur` indexes the loaded block. Past the final block the loaded block is
/// empty and `doc` reports `TERMINATED`.
pub struct Stream {
    pub term: usize,
    block: BlockSegmentPostings,
    cur: usize,
}

/// The streams of the terms this segment holds.
pub fn open(segment: &Segment, terms: &Terms) -> PyResult<Vec<Stream>> {
    let mut streams = Vec::with_capacity(terms.len());
    for (term, key) in terms.keys.iter().enumerate() {
        streams.extend(Stream::open(segment, term, key)?);
    }
    Ok(streams)
}

impl Stream {
    pub fn open(segment: &Segment, term: usize, key: &Term) -> PyResult<Option<Self>> {
        Ok(segment
            .fields
            .inverted
            .read_block_postings(key, IndexRecordOption::WithFreqs)
            .map_err(error)?
            .map(|block| Self { term, block, cur: 0 }))
    }

    /// How many documents of the segment hold the term, deleted ones included.
    pub fn count(&self) -> u64 {
        self.block.doc_freq() as u64
    }

    #[inline]
    pub fn doc(&self) -> DocId {
        self.block.doc(self.cur)
    }

    /// The loaded block's remaining postings as parallel document and term
    /// frequency slices.
    fn postings(&self) -> PyResult<(&[DocId], &[u32])> {
        let docs = self.block.docs();
        let freqs = self.block.freqs();
        if freqs.len() < docs.len() {
            return Err(invalid("lexical term frequencies are missing"));
        }
        Ok((&docs[self.cur..], &freqs[self.cur..docs.len()]))
    }

    /// Move to the first posting at or after `target`; targets never decrease.
    pub fn seek(&mut self, target: DocId) {
        if self.doc() >= target {
            return;
        }
        let docs = self.block.docs();
        if docs.last().is_some_and(|&last| last >= target) {
            self.cur += docs[self.cur..].partition_point(|&doc| doc < target);
        } else {
            self.cur = self.block.seek(target);
        }
    }

    /// How often `target` holds the term, or None. Targets never decrease.
    pub fn frequency(&mut self, target: DocId) -> PyResult<Option<u32>> {
        self.seek(target);
        if self.doc() != target {
            return Ok(None);
        }
        Ok(Some(self.postings()?.1[0]))
    }

    /// Visit every posting below `end` in order and stop on the first at or after it.
    pub fn scan(&mut self, end: DocId, mut visit: impl FnMut(DocId, u32)) -> PyResult<()> {
        while self.doc() < end {
            let (docs, freqs) = self.postings()?;
            let taken = docs.partition_point(|&doc| doc < end);
            for (&doc, &freq) in docs[..taken].iter().zip(freqs) {
                visit(doc, freq);
            }
            if taken == docs.len() {
                self.block.advance();
                self.cur = 0;
            } else {
                self.cur += taken;
            }
        }
        Ok(())
    }
}

/// Whether to seek to each candidate rather than scan `width` documents.
pub fn seeks(postings: u64, width: u64, segment_docs: u64, candidates: usize) -> bool {
    let expected = postings.saturating_mul(width) / segment_docs.max(1);
    (candidates as u64).saturating_mul(SEEK_COST) < expected
}

#[cfg(test)]
mod tests {
    use super::seeks;

    #[test]
    fn a_stream_seeks_only_while_scanning_would_cost_more() {
        // Every document of a 3,000-document segment holds the term.
        assert!(seeks(3000, 3000, 3000, 120));
        assert!(!seeks(1500, 3000, 3000, 120));
        // The boundary counts a seek as sixteen scanned postings.
        assert!(seeks(4096, 4096, 4096, 255));
        assert!(!seeks(4096, 4096, 4096, 256));
        // A window narrower than the segment expects proportionally fewer postings.
        assert!(!seeks(4096, 1024, 4096, 64));
        assert!(!seeks(0, 4096, 4096, 0));
    }
}
