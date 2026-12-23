//! A lower bound of each form's final cutoff, from its rarest terms alone.
//!
//! Every full score is at least its partial score over a subset of terms, so
//! the fiftieth-best partial score cannot exceed the fiftieth-best full score.
//! Only eligible documents count and the same formula applies. The bound only
//! skips work and never enters a returned score.
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use pyo3::PyResult;
use tantivy::{DocId, TERMINATED};

use super::head::Score;
use super::masks::Masks;
use super::postings::Stream;
use crate::segment::{Segment, segments};
use super::terms::{Terms, contribution};
use crate::index::State;

/// Postings this pass may traverse, as a fraction of the population between a
/// floor and a ceiling. A different budget never changes results. The ceiling
/// bounds the pass, whose postings the main loop reads again, on corpora past
/// a million rows.
const BUDGET_FRACTION: u64 = 16;
const BUDGET_FLOOR: u64 = 4096;
const BUDGET_CEILING: u64 = 65_536;

struct Posting {
    /// Segment and document, so that sorting groups a document's terms.
    place: (usize, DocId),
    term: usize,
    tf: u32,
}

/// The best scores of one form so far.
struct Best {
    limit: usize,
    scores: BinaryHeap<Reverse<Score>>,
}

impl Best {
    fn offer(&mut self, score: f64) {
        if score <= 0.0 {
            return;
        }
        if self.scores.len() < self.limit {
            self.scores.push(Reverse(Score(score)));
        } else if let Some(mut worst) = self.scores.peek_mut()
            && score > worst.0.0
        {
            *worst = Reverse(Score(score));
        }
    }

    fn cutoff(&self) -> f64 {
        match self.scores.peek() {
            Some(worst) if self.scores.len() >= self.limit => worst.0.0,
            _ => f64::NEG_INFINITY,
        }
    }
}

pub fn floors(state: &State, terms: &Terms, masks: &mut Masks, limit: usize) -> PyResult<Vec<f64>> {
    let budget = (state.searcher.num_docs() / BUDGET_FRACTION).clamp(BUDGET_FLOOR, BUDGET_CEILING);
    let rare = rare_terms(&terms.counts, budget);
    if rare.is_empty() || terms.average == 0.0 {
        return Ok(vec![f64::NEG_INFINITY; terms.forms.len()]);
    }
    let segments: Vec<_> = segments(state).collect();
    let postings = read(&segments, terms, &rare, budget)?;
    let mut best: Vec<_> = terms.forms.iter().map(|_| Best { limit, scores: BinaryHeap::new() }).collect();
    let mut row = vec![0.0f64; terms.len()];
    for document in postings.chunk_by(|a, b| a.place == b.place) {
        let (segment, doc) = document[0].place;
        let segment = &segments[segment];
        let atom = segment.atom(doc)?;
        if !segment.is_alive(doc) || !masks.contains(atom) {
            continue;
        }
        let norm = terms.norm(segment.length(doc)?);
        for posting in document {
            row[posting.term] = contribution(terms.weights[posting.term], posting.tf, norm);
        }
        for (best, form) in best.iter_mut().zip(&terms.forms) {
            best.offer(form.iter().fold(0.0, |score, &term| score + row[term]));
        }
        for posting in document {
            row[posting.term] = 0.0;
        }
    }
    Ok(best.iter().map(Best::cutoff).collect())
}

/// The rarest terms whose postings fit the budget together, in term order.
fn rare_terms(counts: &[u64], budget: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..counts.len()).filter(|&term| counts[term] != 0).collect();
    order.sort_by_key(|&term| counts[term]);
    let mut spent = 0u64;
    order.retain(|&term| {
        let fits = spent + counts[term] <= budget;
        spent += if fits { counts[term] } else { 0 };
        fits
    });
    order.sort_unstable();
    order
}

fn read(segments: &[Segment], terms: &Terms, rare: &[usize], budget: u64) -> PyResult<Vec<Posting>> {
    let mut postings = Vec::new();
    let mut remaining = budget;
    for (number, segment) in segments.iter().enumerate() {
        for &term in rare {
            let Some(mut stream) = Stream::open(segment, term, &terms.keys[term])? else { continue };
            // SQL counts only live documents; unmerged streams can still
            // contain deleted ones. Bound physical work and storage too.
            if stream.count() > remaining {
                continue;
            }
            remaining -= stream.count();
            stream.scan(TERMINATED, |doc, tf| postings.push(Posting { place: (number, doc), term, tf }))?;
        }
    }
    postings.sort_unstable_by_key(|posting| posting.place);
    Ok(postings)
}
