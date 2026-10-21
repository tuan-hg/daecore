//! Exact BM25, one posting traversal for shared terms, bounded top50 and tie counts.
//!
//! Scoring skips documents that cannot reach the current top-50 threshold.
//! Each term's contribution is strictly below `idf * (k1 + 1)`, so a document
//! whose terms' bounds sum to at most the worst retained score cannot enter the
//! head, tie with it, or change any tie rank the result reports. A warm-up pass
//! over the rarest terms seeds that threshold with a lower bound of the final
//! cutoff, so the skip applies from the first window instead of after the head
//! has filled in corpus order. Candidate documents are still scored term by
//! term in the original order, so every returned score and rank is
//! bit-identical to a full traversal.
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashSet};

use pyo3::PyResult;
use pyo3::exceptions::PyValueError;
use tantivy::fastfield::AliveBitSet;
use tantivy::postings::BlockSegmentPostings;
use tantivy::schema::IndexRecordOption;
use tantivy::{DocId, DocSet, TERMINATED, Term};

use crate::index::{Fields, State, error, invalid};

const K1: f64 = 1.2;
const B: f64 = 0.75;
const IDF_FLOOR: f64 = 1e-6;
const MAX_QUERY_TERMS: usize = 32;
const WINDOW: u32 = 4096;
/// Relative margin on summed term bounds before a document is skipped, so
/// floating-point rounding of the bound sum can never prune a document whose
/// exact score reaches the threshold.
const BOUND_MARGIN: f64 = 1e-9;
/// Postings the warm-up pass may traverse, as a fraction of the population
/// between a floor and a ceiling. The pass only lowers work; a different
/// budget never changes results. The ceiling keeps the pass, which the main
/// window loop traverses again, bounded on corpora past a million rows.
const WARMUP_FRACTION: u64 = 16;
const WARMUP_FLOOR: u64 = 4096;
const WARMUP_CEILING: u64 = 65_536;
/// Postings a scan visits for the cost of one seek. A non-essential stream
/// seeks to each candidate only while the postings it would otherwise scan
/// outnumber the candidates by more than this; either route yields the same
/// contributions.
const SEEK_COST: u64 = 16;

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

fn idf(population: u64, count: u64) -> f64 {
    let idf = ((population as f64 - count as f64 + 0.5) / (count as f64 + 0.5)).ln();
    if idf <= 0.0 { IDF_FLOOR } else { idf }
}

#[inline]
fn contribution(weight: f64, tf: u32, norm: f64) -> f64 {
    let tf = tf as f64;
    weight * ((tf * (K1 + 1.0)) / (tf + norm))
}

#[inline]
fn length_norm(length: u64, average: f64) -> f64 {
    K1 * (1.0 - B + B * length as f64 / average)
}

#[derive(Clone)]
struct Hit {
    atom: u64,
    score: f64,
    prefix: u64,
    hash: Option<[u8; 32]>,
}
impl PartialEq for Hit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Hit {}
impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.prefix.cmp(&self.prefix))
            .then_with(|| other.hash.cmp(&self.hash))
            .then_with(|| other.atom.cmp(&self.atom))
    }
}

fn same_group(a: &Hit, b: &Hit) -> bool {
    a.score == b.score && a.prefix == b.prefix
}

fn resolve_group(state: &State, heap: &mut BinaryHeap<Reverse<Hit>>, member: &Hit) -> PyResult<()> {
    let mut entries = Vec::with_capacity(heap.len());
    while let Some(Reverse(mut hit)) = heap.pop() {
        if same_group(&hit, member) && hit.hash.is_none() {
            hit.hash = Some(state.full_hash(hit.atom)?);
        }
        entries.push(Reverse(hit));
    }
    *heap = BinaryHeap::from(entries);
    Ok(())
}

fn collect(
    state: &State,
    heap: &mut BinaryHeap<Reverse<Hit>>,
    mut hit: Hit,
    limit: usize,
) -> PyResult<()> {
    if heap.len() < limit {
        heap.push(Reverse(hit));
        return Ok(());
    }
    let worst = heap.peek().unwrap().0.clone();
    let primary = hit
        .score
        .total_cmp(&worst.score)
        .then_with(|| worst.prefix.cmp(&hit.prefix));
    if primary == Ordering::Less {
        return Ok(());
    }
    // Never discard an unresolved prefix collision. Resolve just that small
    // heap group against full hashes, including a tied incoming candidate.
    if primary == Ordering::Equal || heap.iter().filter(|h| same_group(&h.0, &worst)).count() > 1 {
        resolve_group(state, heap, &worst)?;
    }
    if primary == Ordering::Equal {
        hit.hash = Some(state.full_hash(hit.atom)?);
    }
    if hit > heap.peek().unwrap().0 {
        *heap.peek_mut().unwrap() = Reverse(hit);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Score(f64);
impl PartialEq for Score {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Score {}
impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Eligibility bitmaps by block, kept sorted so a run of nearby identities
/// resolves against the block found last.
struct Masks {
    blocks: Vec<(u64, Vec<u8>)>,
    rows: u64,
}
impl Masks {
    fn new(mut blocks: Vec<(u64, Vec<u8>)>, rows: u64) -> PyResult<Self> {
        if rows == 0
            || rows % 8 != 0
            || blocks.iter().any(|(_, data)| data.len() as u64 != rows / 8)
        {
            return Err(PyValueError::new_err("invalid lexical eligibility masks"));
        }
        blocks.sort_by_key(|(block, _)| *block);
        if blocks.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(PyValueError::new_err("duplicate lexical eligibility block"));
        }
        Ok(Self { blocks, rows })
    }
    fn contains(&self, atom: u64, cursor: &mut usize) -> bool {
        let block = atom / self.rows;
        if self.blocks.get(*cursor).is_none_or(|(id, _)| *id != block) {
            match self.blocks.binary_search_by_key(&block, |(id, _)| *id) {
                Ok(position) => *cursor = position,
                Err(_) => return false,
            }
        }
        let bits = &self.blocks[*cursor].1;
        bits[((atom % self.rows) / 8) as usize] & (1 << (atom % 8)) != 0
    }
}

/// Complete keyword membership as sparse bitmaps, without scores or a head cap.
pub fn matching(
    state: &State,
    terms: Vec<String>,
    block_rows: u64,
) -> PyResult<Vec<(u64, Vec<u8>)>> {
    let terms: HashSet<_> = terms.into_iter().collect();
    if terms.len() > MAX_QUERY_TERMS {
        return Err(PyValueError::new_err(
            "keyword queries accept at most 32 distinct terms",
        ));
    }
    if block_rows != crate::membership::ROWS {
        return Err(PyValueError::new_err(
            "invalid lexical membership block size",
        ));
    }
    let field = state
        .searcher
        .schema()
        .get_field("content")
        .map_err(error)?;
    let mut blocks: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
    for (segment, fields) in state.searcher.segment_readers().iter().zip(&state.fields) {
        let alive = segment.alive_bitset();
        for text in &terms {
            let term = Term::from_field_text(field, text);
            if let Some(mut postings) = fields
                .inverted
                .read_postings(&term, IndexRecordOption::Basic)
                .map_err(error)?
            {
                while postings.doc() != TERMINATED {
                    let doc = postings.doc();
                    if alive.is_none_or(|a| a.is_alive(doc)) {
                        let atom = fields
                            .atom
                            .first(doc)
                            .ok_or_else(|| invalid("lexical atom identity is missing"))?;
                        let bits = blocks
                            .entry(atom / block_rows)
                            .or_insert_with(|| vec![0; (block_rows / 8) as usize]);
                        bits[((atom % block_rows) / 8) as usize] |= 1 << (atom % 8);
                    }
                    postings.advance();
                }
            }
        }
    }
    Ok(blocks.into_iter().collect())
}

/// One term's postings within one segment, read a block at a time. `cur`
/// indexes the loaded block; past the final block the loaded block is empty
/// and `doc` reports `TERMINATED`.
struct Stream {
    block: BlockSegmentPostings,
    cur: usize,
    weight: f64,
}

impl Stream {
    fn open(fields: &Fields, term: &Term, weight: f64) -> PyResult<Option<Self>> {
        Ok(fields
            .inverted
            .read_block_postings(term, IndexRecordOption::WithFreqs)
            .map_err(error)?
            .map(|block| Self { block, cur: 0, weight }))
    }

    #[inline]
    fn doc(&self) -> DocId {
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
    fn seek(&mut self, target: DocId) {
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
}

/// Visit every posting of `stream` below `end` in order and leave the stream
/// on its first posting at or after `end`.
fn scan(stream: &mut Stream, end: DocId, mut visit: impl FnMut(DocId, u32)) -> PyResult<()> {
    while stream.doc() < end {
        let (docs, freqs) = stream.postings()?;
        let taken = docs.partition_point(|&doc| doc < end);
        for (&doc, &freq) in docs[..taken].iter().zip(freqs) {
            visit(doc, freq);
        }
        if taken == docs.len() {
            stream.block.advance();
            stream.cur = 0;
        } else {
            stream.cur += taken;
        }
    }
    Ok(())
}

/// Whether a non-essential stream should seek to each candidate rather than
/// scan the window.
fn seeks(postings: u64, width: u64, segment_docs: u64, candidates: usize) -> bool {
    let expected = postings.saturating_mul(width) / segment_docs.max(1);
    (candidates as u64).saturating_mul(SEEK_COST) < expected
}

/// Per-window scratch: which documents the essential terms nominated and for
/// which forms, their eligibility, identity and length norm, and one column
/// per term of frequencies and contributions so accumulation runs across
/// documents rather than as one dependent chain per document.
struct Window {
    size: usize,
    nominated: Vec<u8>,
    eligibility: Vec<u8>,
    tfs: Vec<u32>,
    values: Vec<f64>,
    scores: Vec<f64>,
    norms: Vec<f64>,
    atoms: Vec<u64>,
    touched: Vec<usize>,
    eligible: Vec<usize>,
    docs: Vec<DocId>,
    atom_values: Vec<Option<u64>>,
    length_values: Vec<Option<u64>>,
}

impl Window {
    fn new(terms: usize) -> Self {
        let size = WINDOW as usize;
        Self {
            size,
            nominated: vec![0; size],
            eligibility: vec![0; size],
            tfs: vec![0; size * terms],
            values: vec![0.0; size * terms],
            scores: vec![0.0; size],
            norms: vec![0.0; size],
            atoms: vec![0; size],
            touched: Vec::with_capacity(size),
            eligible: Vec::with_capacity(size),
            docs: Vec::with_capacity(size),
            atom_values: Vec::with_capacity(size),
            length_values: Vec::with_capacity(size),
        }
    }

    fn begin(&mut self) {
        self.nominated.fill(0);
        self.eligibility.fill(0);
        self.touched.clear();
        self.eligible.clear();
    }

    fn column<T>(matrix: &[T], size: usize, index: usize) -> &[T] {
        &matrix[index * size..(index + 1) * size]
    }

    fn column_mut<T>(matrix: &mut [T], size: usize, index: usize) -> &mut [T] {
        &mut matrix[index * size..(index + 1) * size]
    }

    /// Settle the nominated documents: eligibility and identity from one
    /// batched atom read, then length norms and the essential terms'
    /// contributions for the eligible ones from one batched length read.
    /// The other terms' columns are cleared for those documents so a later
    /// scan or seek only has to write the postings that exist.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        fields: &Fields,
        alive: Option<&AliveBitSet>,
        masks: &Masks,
        cursor: &mut usize,
        start: DocId,
        average: f64,
        weights: &[f64],
        essential: &[bool],
    ) -> PyResult<()> {
        self.touched.sort_unstable();
        self.docs.clear();
        self.docs.extend(self.touched.iter().map(|&offset| start + offset as u32));
        self.atom_values.clear();
        self.atom_values.resize(self.docs.len(), None);
        fields.atom.first_vals(&self.docs, &mut self.atom_values);
        for (position, &offset) in self.touched.iter().enumerate() {
            let atom = self.atom_values[position]
                .ok_or_else(|| invalid("lexical atom identity is missing"))?;
            let doc = self.docs[position];
            if alive.is_none_or(|a| a.is_alive(doc)) && masks.contains(atom, cursor) {
                self.eligibility[offset] = 1;
                self.atoms[offset] = atom;
                self.eligible.push(offset);
            } else {
                self.eligibility[offset] = 2;
            }
        }
        if self.eligible.is_empty() {
            return Ok(());
        }
        if average == 0.0 {
            return Err(invalid("lexical tokens have zero average length"));
        }
        self.docs.clear();
        self.docs.extend(self.eligible.iter().map(|&offset| start + offset as u32));
        self.length_values.clear();
        self.length_values.resize(self.docs.len(), None);
        fields.length.first_vals(&self.docs, &mut self.length_values);
        for (position, &offset) in self.eligible.iter().enumerate() {
            let length = self.length_values[position]
                .ok_or_else(|| invalid("lexical length is missing"))?;
            self.norms[offset] = length_norm(length, average);
        }
        for (index, &weight) in weights.iter().enumerate() {
            let values = Self::column_mut(&mut self.values, self.size, index);
            if essential[index] {
                let tfs = Self::column(&self.tfs, self.size, index);
                for &offset in &self.eligible {
                    let tf = tfs[offset];
                    values[offset] = if tf == 0 { 0.0 } else { contribution(weight, tf, self.norms[offset]) };
                }
            } else {
                for &offset in &self.eligible {
                    values[offset] = 0.0;
                }
            }
        }
        Ok(())
    }

    /// Forget the essential terms' frequencies for the window's documents.
    fn clear_frequencies(&mut self, essential: &[bool]) {
        for index in (0..essential.len()).filter(|&index| essential[index]) {
            let tfs = Self::column_mut(&mut self.tfs, self.size, index);
            for &offset in &self.touched {
                tfs[offset] = 0;
            }
        }
    }
}

/// A lower bound of each form's final cutoff from its rarest terms alone.
///
/// Every full score is at least its partial score over a subset of terms, so
/// the fiftieth-best partial score cannot exceed the fiftieth-best full score.
/// Only eligible documents count and the same per-term formula applies; the
/// bound is used for skipping only and never enters a returned score.
#[allow(clippy::too_many_arguments)]
fn warmup_floors(
    state: &State,
    field: tantivy::schema::Field,
    terms: &[(String, u64)],
    weights: &[f64],
    form_terms: &[Vec<usize>],
    population: u64,
    average: f64,
    masks: &Masks,
    limit: usize,
) -> PyResult<Vec<f64>> {
    let budget = (population / WARMUP_FRACTION).clamp(WARMUP_FLOOR, WARMUP_CEILING);
    let mut by_rarity: Vec<usize> = (0..terms.len()).collect();
    by_rarity.sort_by_key(|&index| terms[index].1);
    let mut cheap = vec![false; terms.len()];
    let mut spent = 0u64;
    for &index in &by_rarity {
        let count = terms[index].1;
        if count == 0 || spent + count > budget {
            continue;
        }
        spent += count;
        cheap[index] = true;
    }
    let mut floors = vec![f64::NEG_INFINITY; form_terms.len()];
    if !cheap.iter().any(|&flag| flag) || average == 0.0 {
        return Ok(floors);
    }
    // Every cheap posting as (segment, document) key, term and frequency;
    // sorting groups each document's cheap terms together.
    let mut entries: Vec<(u64, u32, u32)> = Vec::with_capacity(spent as usize);
    let mut remaining = budget;
    for (segment_index, fields) in state.fields.iter().enumerate() {
        for (index, (text, _)) in terms.iter().enumerate() {
            if !cheap[index] {
                continue;
            }
            let Some(mut stream) = Stream::open(fields, &Term::from_field_text(field, text), weights[index])? else {
                continue;
            };
            // SQL counts only live documents; unmerged streams can still
            // contain deleted ones. Bound physical work and storage too.
            let postings = stream.block.doc_freq() as u64;
            if postings > remaining {
                continue;
            }
            remaining -= postings;
            scan(&mut stream, TERMINATED, |doc, freq| {
                entries.push((((segment_index as u64) << 32) | doc as u64, index as u32, freq));
            })?;
        }
    }
    entries.sort_unstable_by_key(|entry| entry.0);
    let mut heaps: Vec<BinaryHeap<Reverse<Score>>> = form_terms.iter().map(|_| BinaryHeap::new()).collect();
    let mut row = vec![0.0f64; terms.len()];
    let mut cursor = 0usize;
    let mut position = 0;
    while position < entries.len() {
        let key = entries[position].0;
        let mut next = position + 1;
        while next < entries.len() && entries[next].0 == key {
            next += 1;
        }
        let group = &entries[position..next];
        position = next;
        let segment_index = (key >> 32) as usize;
        let doc = key as u32;
        let segment = &state.searcher.segment_readers()[segment_index];
        let fields = &state.fields[segment_index];
        let atom = fields
            .atom
            .first(doc)
            .ok_or_else(|| invalid("lexical atom identity is missing"))?;
        if !(segment.alive_bitset().is_none_or(|a| a.is_alive(doc)) && masks.contains(atom, &mut cursor)) {
            continue;
        }
        let length = fields
            .length
            .first(doc)
            .ok_or_else(|| invalid("lexical length is missing"))?;
        let norm = length_norm(length, average);
        for &(_, index, tf) in group {
            row[index as usize] = contribution(weights[index as usize], tf, norm);
        }
        for (form, indices) in form_terms.iter().enumerate() {
            let mut score = 0.0f64;
            for &index in indices {
                score += row[index];
            }
            if score <= 0.0 {
                continue;
            }
            let heap = &mut heaps[form];
            if heap.len() < limit {
                heap.push(Reverse(Score(score)));
            } else if score > heap.peek().unwrap().0.0 {
                *heap.peek_mut().unwrap() = Reverse(Score(score));
            }
        }
        for &(_, index, _) in group {
            row[index as usize] = 0.0;
        }
    }
    for (form, heap) in heaps.iter().enumerate() {
        if heap.len() >= limit {
            floors[form] = heap.peek().unwrap().0.0;
        }
    }
    Ok(floors)
}

pub fn rank(
    state: &State,
    forms: Vec<Vec<(String, u64)>>,
    average: f64,
    masks: Vec<(u64, Vec<u8>)>,
    block_rows: u64,
    limit: usize,
    watched: Vec<u64>,
) -> PyResult<Vec<Vec<(u64, f64, f64)>>> {
    if limit == 0 {
        return Err(PyValueError::new_err(
            "lexical candidate limit must be positive",
        ));
    }
    if forms.is_empty() || forms.len() > 3 || forms.iter().any(|f| f.len() > MAX_QUERY_TERMS) {
        return Err(PyValueError::new_err(
            "lexical search accepts one to three forms of at most 32 terms",
        ));
    }
    if watched.len() > forms.len() * limit {
        return Err(PyValueError::new_err(
            "watched lexical peers must fit the dense candidate union",
        ));
    }
    let watched: HashSet<_> = watched.into_iter().collect();
    let mut peers: Vec<Vec<Hit>> = forms.iter().map(|_| Vec::new()).collect();
    let population = state.searcher.num_docs();
    if population == 0 {
        return Ok(forms.iter().map(|_| Vec::new()).collect());
    }
    if !average.is_finite() || average < 0.0 {
        return Err(PyValueError::new_err("invalid lexical average length"));
    }
    let masks = Masks::new(masks, block_rows)?;
    let field = state
        .searcher
        .schema()
        .get_field("content")
        .map_err(error)?;
    let mut terms: Vec<(String, u64)> = Vec::new();
    let mut form_terms = Vec::new();
    for form in &forms {
        let mut indices = Vec::new();
        for term in form {
            if term.1 > population {
                return Err(invalid("lexical term count exceeds the population"));
            }
            let index = terms.iter().position(|t| t.0 == term.0).unwrap_or_else(|| {
                terms.push(term.clone());
                terms.len() - 1
            });
            if terms[index].1 != term.1 {
                return Err(invalid("inconsistent lexical term counts"));
            }
            if !indices.contains(&index) {
                indices.push(index);
            }
        }
        form_terms.push(indices);
    }
    let weights: Vec<f64> = terms
        .iter()
        .map(|(_, count)| idf(population, *count))
        .collect();
    // Strict per-term upper bound: tf * (k1 + 1) / (tf + norm) < k1 + 1 because
    // every length norm is positive.
    let bounds: Vec<f64> = weights.iter().map(|weight| weight * (K1 + 1.0)).collect();
    let form_order: Vec<Vec<usize>> = form_terms
        .iter()
        .map(|indices| {
            let mut order = indices.clone();
            order.sort_by(|a, b| bounds[*a].total_cmp(&bounds[*b]));
            order
        })
        .collect();
    let mut heaps: Vec<BinaryHeap<Reverse<Hit>>> =
        forms.iter().map(|_| BinaryHeap::new()).collect();
    let mut groups: Vec<BTreeMap<Score, u64>> = forms.iter().map(|_| BTreeMap::new()).collect();
    let floors = warmup_floors(state, field, &terms, &weights, &form_terms, population, average, &masks, limit)?;
    let mut window = Window::new(terms.len());
    let size = window.size;
    let mut essential = vec![true; terms.len()];
    let mut nominates = vec![0u8; terms.len()];
    let mut cursor = 0usize;
    for (segment, fields) in state.searcher.segment_readers().iter().zip(&state.fields) {
        let alive = segment.alive_bitset();
        let segment_docs = segment.max_doc();
        let mut streams = Vec::with_capacity(terms.len());
        for ((text, _), &weight) in terms.iter().zip(&weights) {
            streams.push(Stream::open(fields, &Term::from_field_text(field, text), weight)?);
        }
        loop {
            // A term is essential for a form while the bounds of the lighter
            // terms cannot reach that form's retained cutoff. Thresholds only
            // rise, so a term never becomes essential again once it is not.
            essential.fill(false);
            nominates.fill(0);
            for (form, order) in form_order.iter().enumerate() {
                let retained = match heaps[form].peek() {
                    Some(worst) if heaps[form].len() >= limit => worst.0.score,
                    _ => f64::NEG_INFINITY,
                };
                let threshold = retained.max(floors[form]);
                let mut cumulative = 0.0f64;
                let mut skipping = true;
                for &index in order {
                    cumulative += bounds[index];
                    if skipping && cumulative * (1.0 + BOUND_MARGIN) <= threshold {
                        continue;
                    }
                    skipping = false;
                    essential[index] = true;
                    nominates[index] |= 1 << form;
                }
            }
            let first = streams
                .iter()
                .enumerate()
                .filter(|(index, stream)| essential[*index] && stream.is_some())
                .map(|(_, stream)| stream.as_ref().unwrap().doc())
                .min()
                .unwrap_or(TERMINATED);
            if first == TERMINATED {
                break;
            }
            let start = first / WINDOW * WINDOW;
            let end = (start + WINDOW).min(segment_docs);
            window.begin();
            // Essential terms nominate the window's candidates, per form.
            for (index, stream) in streams.iter_mut().enumerate() {
                if !essential[index] {
                    continue;
                }
                let Some(stream) = stream else { continue };
                let bits = nominates[index];
                let (nominated, touched) = (&mut window.nominated, &mut window.touched);
                let tfs = Window::column_mut(&mut window.tfs, size, index);
                scan(stream, end, |doc, freq| {
                    let offset = (doc - start) as usize;
                    if nominated[offset] == 0 {
                        touched.push(offset);
                    }
                    nominated[offset] |= bits;
                    tfs[offset] = freq;
                })?;
            }
            window.resolve(fields, alive, &masks, &mut cursor, start, average, &weights, &essential)?;
            // The remaining terms only contribute to eligible candidates, by
            // seeking to each or by scanning the window, whichever is cheaper.
            if !window.eligible.is_empty() {
                for (index, stream) in streams.iter_mut().enumerate() {
                    if essential[index] {
                        continue;
                    }
                    let Some(stream) = stream else { continue };
                    let weight = stream.weight;
                    let postings = stream.block.doc_freq() as u64;
                    let (eligibility, norms) = (&window.eligibility, &window.norms);
                    let values = Window::column_mut(&mut window.values, size, index);
                    if seeks(postings, (end - start) as u64, segment_docs as u64, window.eligible.len()) {
                        for &offset in &window.eligible {
                            let target = start + offset as u32;
                            stream.seek(target);
                            if stream.doc() == target {
                                let (_, freqs) = stream.postings()?;
                                values[offset] = contribution(weight, freqs[0], norms[offset]);
                            }
                        }
                    } else {
                        stream.seek(start);
                        scan(stream, end, |doc, freq| {
                            let offset = (doc - start) as usize;
                            if eligibility[offset] == 1 {
                                values[offset] = contribution(weight, freq, norms[offset]);
                            }
                        })?;
                    }
                }
            }
            for (form, indices) in form_terms.iter().enumerate() {
                for &offset in &window.eligible {
                    window.scores[offset] = 0.0;
                }
                for &index in indices {
                    let values = Window::column(&window.values, size, index);
                    for &offset in &window.eligible {
                        window.scores[offset] += values[offset];
                    }
                }
                let nominated = 1u8 << form;
                for &offset in &window.eligible {
                    // A document nominated only by another form's essential
                    // terms holds none of this form's, so its score for this
                    // form stays below the form's threshold.
                    if window.nominated[offset] & nominated == 0 {
                        continue;
                    }
                    let score = window.scores[offset];
                    if score <= 0.0 {
                        continue;
                    }
                    // Below the retained cutoff nothing about the result can
                    // change: the head, its tie counts, and peer credit all use
                    // scores at or above that cutoff, which never falls.
                    if let Some(worst) = heaps[form].peek()
                        && heaps[form].len() >= limit
                        && score < worst.0.score
                    {
                        continue;
                    }
                    let key = Score(score);
                    let group = &mut groups[form];
                    if let Some(count) = group.get_mut(&key) {
                        *count += 1;
                    } else if group.len() < limit || key > *group.first_key_value().unwrap().0 {
                        group.insert(key, 1);
                        if group.len() > limit {
                            group.pop_first();
                        }
                    }
                    let doc = start + offset as u32;
                    let hit = Hit {
                        atom: window.atoms[offset],
                        score,
                        prefix: fields
                            .prefix
                            .first(doc)
                            .ok_or_else(|| invalid("lexical hash prefix is missing"))?,
                        hash: None,
                    };
                    if watched.contains(&hit.atom) {
                        peers[form].push(hit.clone());
                    }
                    collect(state, &mut heaps[form], hit, limit)?;
                }
            }
            window.clear_frequencies(&essential);
        }
    }
    let mut output = Vec::new();
    for (form, mut heap) in heaps.into_iter().enumerate() {
        // Dense peers at the cutoff receive the complete tie's credit. Put
        // them through the same full-hash resolver as the retained head;
        // prefix collisions must never fall back to insertion identity.
        if let Some(cutoff) = heap.peek().map(|hit| hit.0.score) {
            let selected: HashSet<_> = heap.iter().map(|hit| hit.0.atom).collect();
            heap.extend(peers[form].drain(..)
                .filter(|hit| hit.score >= cutoff && !selected.contains(&hit.atom))
                .map(Reverse));
        }
        let mut entries: Vec<_> = heap.into_iter().map(|h| h.0).collect();
        entries.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.prefix.cmp(&b.prefix)));
        let mut start = 0;
        while start < entries.len() {
            let mut end = start + 1;
            while end < entries.len() && same_group(&entries[start], &entries[end]) {
                end += 1;
            }
            if end - start > 1 {
                for hit in &mut entries[start..end] {
                    if hit.hash.is_none() {
                        hit.hash = Some(state.full_hash(hit.atom)?);
                    }
                }
            }
            start = end;
        }
        entries.sort_by(|a, b| b.cmp(a));
        let mut result = Vec::new();
        for hit in entries {
            let key = Score(hit.score);
            let above: u64 = groups[form]
                .range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded))
                .map(|(_, n)| n)
                .sum();
            let equal = groups[form][&key];
            result.push((hit.atom, hit.score, above as f64 + (equal + 1) as f64 / 2.0));
        }
        output.push(result);
    }
    Ok(output)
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
