//! Exact BM25, one posting traversal for shared terms, bounded top50 and tie counts.
//!
//! Scoring skips documents that cannot reach the current top-50 threshold.
//! Each term's contribution is strictly below `idf * (k1 + 1)`, so a document
//! whose terms' bounds sum to at most the worst retained score cannot enter the
//! head, tie with it, or change any tie rank the result reports. A first pass
//! over the rarest terms seeds that threshold with a lower bound of the final
//! cutoff, so the skip applies from the first window instead of after the head
//! has filled in corpus order. Candidate documents are still scored term by
//! term in the original order, so every returned score and rank is
//! bit-identical to a full traversal.
mod floors;
mod head;
mod masks;
mod postings;
mod terms;
mod window;

use std::collections::{BTreeMap, HashSet};

use pyo3::PyResult;
use pyo3::exceptions::PyValueError;
use tantivy::postings::SegmentPostings;
use tantivy::schema::{Field, IndexRecordOption};
use tantivy::{DocSet, TERMINATED, Term};

use crate::index::{State, error};
use crate::segment::{Segment, segments};
use head::{Head, Hit};
use masks::Masks;
use terms::{B, IDF_FLOOR, K1, Terms};
use window::{Plan, Window};

pub use head::Ranked;

const MAX_QUERY_TERMS: usize = 32;
const MAX_FORMS: usize = 3;

#[pyo3::pyfunction]
pub fn ranking_policy() -> String {
    serde_json::json!({
        "engine": "tantivy-exact-bm25",
        "tokens": "unicode61", "k1": K1, "b": B, "idf_floor": IDF_FLOOR,
        "query_term_limit": MAX_QUERY_TERMS, "repeated_terms": "once",
        "cutoff_ties": "text-sha256", "fusion_ties": "full-eligible-average-rank-with-dense-peers"
    })
    .to_string()
}

fn refused<T>(reason: &'static str) -> PyResult<T> {
    Err(PyValueError::new_err(reason))
}

fn content(state: &State) -> PyResult<Field> {
    state.searcher.schema().get_field("content").map_err(error)
}

/// Complete keyword membership as sparse bitmaps, without scores or a head cap.
pub fn matching(state: &State, terms: Vec<String>, block_rows: u64) -> PyResult<Vec<(u64, Vec<u8>)>> {
    let terms: HashSet<_> = terms.into_iter().collect();
    if terms.len() > MAX_QUERY_TERMS {
        return refused("keyword queries accept at most 32 distinct terms");
    }
    if block_rows != crate::membership::ROWS {
        return refused("invalid lexical membership block size");
    }
    let field = content(state)?;
    let mut blocks = BTreeMap::new();
    for segment in segments(state) {
        for text in &terms {
            let term = Term::from_field_text(field, text);
            let postings = segment.fields.inverted.read_postings(&term, IndexRecordOption::Basic);
            if let Some(postings) = postings.map_err(error)? {
                mark(&segment, postings, block_rows, &mut blocks)?;
            }
        }
    }
    Ok(blocks.into_iter().collect())
}

fn mark(segment: &Segment, mut postings: SegmentPostings, rows: u64, blocks: &mut BTreeMap<u64, Vec<u8>>) -> PyResult<()> {
    while postings.doc() != TERMINATED {
        if segment.is_alive(postings.doc()) {
            let atom = segment.atom(postings.doc())?;
            let bits = blocks.entry(atom / rows).or_insert_with(|| vec![0; (rows / 8) as usize]);
            bits[((atom % rows) / 8) as usize] |= 1 << (atom % 8);
        }
        postings.advance();
    }
    Ok(())
}

/// One search as the caller states it. A form is one wording of the question,
/// as words with the number of passages that hold each.
pub struct Search {
    pub forms: Vec<Vec<(String, u64)>>,
    pub average: f64,
    pub masks: Vec<(u64, Vec<u8>)>,
    pub block_rows: u64,
    pub limit: usize,
    pub watched: Vec<u64>,
}

impl Search {
    fn check(&self) -> PyResult<()> {
        if self.limit == 0 {
            return refused("lexical candidate limit must be positive");
        }
        let forms = 1..=MAX_FORMS;
        if !forms.contains(&self.forms.len()) || self.forms.iter().any(|form| form.len() > MAX_QUERY_TERMS) {
            return refused("lexical search accepts one to three forms of at most 32 terms");
        }
        if self.watched.len() > self.forms.len() * self.limit {
            return refused("watched lexical peers must fit the dense candidate union");
        }
        Ok(())
    }
}

pub fn rank(state: &State, search: Search) -> PyResult<Vec<Vec<Ranked>>> {
    search.check()?;
    let population = state.searcher.num_docs();
    if population == 0 {
        return Ok(vec![Vec::new(); search.forms.len()]);
    }
    if !search.average.is_finite() || search.average < 0.0 {
        return refused("invalid lexical average length");
    }
    let mut masks = Masks::new(search.masks, search.block_rows)?;
    let terms = Terms::new(&search.forms, content(state)?, population, search.average)?;
    let watched = search.watched.into_iter().collect();
    let floors = floors::floors(state, &terms, &mut masks, search.limit)?;
    let mut heads: Vec<_> = floors.into_iter().map(|floor| Head::new(state, &watched, search.limit, floor)).collect();
    let mut window = Window::new(terms.len());
    for segment in segments(state) {
        let mut streams = postings::open(&segment, &terms)?;
        loop {
            let plan = Plan::new(&terms, &heads);
            let Some(first) = plan.next(&streams) else { break };
            window.load(first, &segment, &mut masks, &terms, &plan, &mut streams)?;
            for (form, head) in heads.iter_mut().enumerate() {
                window.score(&terms.forms[form]);
                settle(&segment, &window, form, head)?;
            }
        }
    }
    heads.into_iter().map(Head::finish).collect()
}

fn settle(segment: &Segment, window: &Window, form: usize, head: &mut Head) -> PyResult<()> {
    for (doc, atom, score) in window.candidates(form) {
        if head.admits(score) {
            head.offer(Hit { atom, score, prefix: segment.prefix(doc)?, hash: None })?;
        }
    }
    Ok(())
}
