//! A run of documents scored together.
//!
//! The essential terms nominate the documents, one batched read settles which
//! are eligible, and one column per term holds the contributions, so scores
//! accumulate across documents rather than as one dependent chain per document.
use pyo3::PyResult;
use tantivy::{DocId, TERMINATED};

use super::head::Head;
use super::masks::Masks;
use super::postings::{Stream, seeks};
use crate::segment::Segment;
use super::terms::{Terms, contribution};
use crate::index::invalid;

const SIZE: usize = 4096;
/// Relative margin on summed term bounds before a document is skipped, so
/// floating-point rounding of the bound sum can never prune a document whose
/// exact score reaches the threshold.
const BOUND_MARGIN: f64 = 1e-9;

/// Which terms must be read in full for the next window.
pub struct Plan {
    essential: Vec<bool>,
    /// The forms each term nominates documents for, one bit each.
    nominates: Vec<u8>,
}

impl Plan {
    /// A term is essential for a form while the bounds of the lighter terms
    /// cannot reach that form's threshold. Thresholds only rise, so a term
    /// never becomes essential again once it is not.
    pub fn new(terms: &Terms, heads: &[Head]) -> Self {
        let mut plan = Self { essential: vec![false; terms.len()], nominates: vec![0; terms.len()] };
        for (form, (order, head)) in terms.lightest.iter().zip(heads).enumerate() {
            let threshold = head.threshold();
            let mut sum = 0.0f64;
            let skipped = order.iter().take_while(|&&term| {
                sum += terms.bounds[term];
                sum * (1.0 + BOUND_MARGIN) <= threshold
            });
            for &term in &order[skipped.count()..] {
                plan.essential[term] = true;
                plan.nominates[term] |= 1 << form;
            }
        }
        plan
    }

    /// The next document an essential term holds.
    pub fn next(&self, streams: &[Stream]) -> Option<DocId> {
        let docs = streams.iter().filter(|stream| self.essential[stream.term]).map(Stream::doc);
        docs.min().filter(|&doc| doc != TERMINATED)
    }
}

pub struct Window {
    start: DocId,
    end: DocId,
    nominated: Vec<u8>,
    eligibility: Vec<bool>,
    tfs: Vec<u32>,
    values: Vec<f64>,
    scores: Vec<f64>,
    norms: Vec<f64>,
    atoms: Vec<u64>,
    touched: Vec<usize>,
    eligible: Vec<usize>,
    docs: Vec<DocId>,
    column: Vec<Option<u64>>,
}

fn cells<T>(matrix: &mut [T], term: usize) -> &mut [T] {
    &mut matrix[term * SIZE..(term + 1) * SIZE]
}

impl Window {
    pub fn new(terms: usize) -> Self {
        Self {
            start: 0,
            end: 0,
            nominated: vec![0; SIZE],
            eligibility: vec![false; SIZE],
            tfs: vec![0; SIZE * terms],
            values: vec![0.0; SIZE * terms],
            scores: vec![0.0; SIZE],
            norms: vec![0.0; SIZE],
            atoms: vec![0; SIZE],
            touched: Vec::with_capacity(SIZE),
            eligible: Vec::with_capacity(SIZE),
            docs: Vec::with_capacity(SIZE),
            column: Vec::with_capacity(SIZE),
        }
    }

    /// Collect the window that holds `first`, up to every contribution.
    pub fn load(
        &mut self,
        first: DocId,
        segment: &Segment,
        masks: &mut Masks,
        terms: &Terms,
        plan: &Plan,
        streams: &mut [Stream],
    ) -> PyResult<()> {
        self.start = first / SIZE as DocId * SIZE as DocId;
        self.end = (self.start + SIZE as DocId).min(segment.docs);
        self.nominated.fill(0);
        self.eligibility.fill(false);
        self.touched.clear();
        self.eligible.clear();
        self.nominate(plan, streams)?;
        self.identify(segment, masks)?;
        if !self.eligible.is_empty() {
            self.measure(segment, terms)?;
            self.weigh(terms, plan);
            for stream in streams.iter_mut().filter(|stream| !plan.essential[stream.term]) {
                self.complete(stream, terms.weights[stream.term], segment.docs)?;
            }
        }
        self.forget(plan);
        Ok(())
    }

    /// Essential terms nominate the window's candidates, per form.
    fn nominate(&mut self, plan: &Plan, streams: &mut [Stream]) -> PyResult<()> {
        for stream in streams.iter_mut().filter(|stream| plan.essential[stream.term]) {
            let forms = plan.nominates[stream.term];
            let tfs = cells(&mut self.tfs, stream.term);
            stream.scan(self.end, |doc, tf| {
                let offset = (doc - self.start) as usize;
                if self.nominated[offset] == 0 {
                    self.touched.push(offset);
                }
                self.nominated[offset] |= forms;
                tfs[offset] = tf;
            })?;
        }
        self.touched.sort_unstable();
        Ok(())
    }

    /// Settle eligibility and identity from one batched atom read.
    fn identify(&mut self, segment: &Segment, masks: &mut Masks) -> PyResult<()> {
        self.docs.clear();
        self.docs.extend(self.touched.iter().map(|&offset| self.start + offset as DocId));
        self.column.clear();
        self.column.resize(self.docs.len(), None);
        segment.fields.atom.first_vals(&self.docs, &mut self.column);
        for (position, &offset) in self.touched.iter().enumerate() {
            let atom = self.column[position].ok_or_else(|| invalid("lexical atom identity is missing"))?;
            if segment.is_alive(self.docs[position]) && masks.contains(atom) {
                self.eligibility[offset] = true;
                self.atoms[offset] = atom;
                self.eligible.push(offset);
            }
        }
        Ok(())
    }

    /// Length norms of the eligible documents from one batched read.
    fn measure(&mut self, segment: &Segment, terms: &Terms) -> PyResult<()> {
        if terms.average == 0.0 {
            return Err(invalid("lexical tokens have zero average length"));
        }
        self.docs.clear();
        self.docs.extend(self.eligible.iter().map(|&offset| self.start + offset as DocId));
        self.column.clear();
        self.column.resize(self.docs.len(), None);
        segment.fields.length.first_vals(&self.docs, &mut self.column);
        for (position, &offset) in self.eligible.iter().enumerate() {
            let length = self.column[position].ok_or_else(|| invalid("lexical length is missing"))?;
            self.norms[offset] = terms.norm(length);
        }
        Ok(())
    }

    /// The essential terms' contributions. The other terms' columns are
    /// cleared, so completing them only has to write the postings that exist.
    fn weigh(&mut self, terms: &Terms, plan: &Plan) {
        for (term, &weight) in terms.weights.iter().enumerate() {
            let values = cells(&mut self.values, term);
            let tfs = cells(&mut self.tfs, term);
            for &offset in &self.eligible {
                let tf = if plan.essential[term] { tfs[offset] } else { 0 };
                values[offset] = if tf == 0 { 0.0 } else { contribution(weight, tf, self.norms[offset]) };
            }
        }
    }

    /// Another term's contributions to the eligible documents, by seeking to
    /// each or by scanning the window, whichever is cheaper.
    fn complete(&mut self, stream: &mut Stream, weight: f64, segment_docs: DocId) -> PyResult<()> {
        let values = cells(&mut self.values, stream.term);
        if seeks(stream.count(), (self.end - self.start) as u64, segment_docs as u64, self.eligible.len()) {
            for &offset in &self.eligible {
                if let Some(tf) = stream.frequency(self.start + offset as DocId)? {
                    values[offset] = contribution(weight, tf, self.norms[offset]);
                }
            }
            return Ok(());
        }
        stream.seek(self.start);
        stream.scan(self.end, |doc, tf| {
            let offset = (doc - self.start) as usize;
            if self.eligibility[offset] {
                values[offset] = contribution(weight, tf, self.norms[offset]);
            }
        })
    }

    /// Clear the essential terms' frequencies for the next window.
    fn forget(&mut self, plan: &Plan) {
        for term in (0..plan.essential.len()).filter(|&term| plan.essential[term]) {
            let tfs = cells(&mut self.tfs, term);
            for &offset in &self.touched {
                tfs[offset] = 0;
            }
        }
    }

    /// Add up one form's terms, in the form's own order.
    pub fn score(&mut self, form: &[usize]) {
        for &offset in &self.eligible {
            self.scores[offset] = 0.0;
        }
        for &term in form {
            let values = cells(&mut self.values, term);
            for &offset in &self.eligible {
                self.scores[offset] += values[offset];
            }
        }
    }

    /// Document, atom and score of the form's candidates. A document that only
    /// another form's essential terms nominated holds none of this form's, so
    /// its score for this form stays below the form's threshold.
    pub fn candidates(&self, form: usize) -> impl Iterator<Item = (DocId, u64, f64)> {
        self.eligible
            .iter()
            .filter(move |&&offset| self.nominated[offset] & (1 << form) != 0)
            .map(|&offset| (self.start + offset as DocId, self.atoms[offset], self.scores[offset]))
    }
}
