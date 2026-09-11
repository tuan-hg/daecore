//! Exact BM25, one posting traversal for shared terms, bounded top50 and tie counts.
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use pyo3::PyResult;
use pyo3::exceptions::PyValueError;
use tantivy::postings::Postings;
use tantivy::schema::IndexRecordOption;
use tantivy::{DocSet, TERMINATED, Term};

use crate::index::{State, error, invalid};

const K1: f64 = 1.2;
const B: f64 = 0.75;
const IDF_FLOOR: f64 = 1e-6;
const MAX_QUERY_TERMS: usize = 32;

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

struct Masks {
    blocks: HashMap<u64, Vec<u8>>,
    rows: u64,
}
impl Masks {
    fn new(blocks: Vec<(u64, Vec<u8>)>, rows: u64) -> PyResult<Self> {
        if rows == 0
            || rows % 8 != 0
            || blocks.iter().any(|(_, data)| data.len() as u64 != rows / 8)
        {
            return Err(PyValueError::new_err("invalid lexical eligibility masks"));
        }
        let count = blocks.len();
        let blocks: HashMap<_, _> = blocks.into_iter().collect();
        if blocks.len() != count {
            return Err(PyValueError::new_err("duplicate lexical eligibility block"));
        }
        Ok(Self { blocks, rows })
    }
    fn contains(&self, atom: u64) -> bool {
        self.blocks
            .get(&(atom / self.rows))
            .is_some_and(|bits| bits[((atom % self.rows) / 8) as usize] & (1 << (atom % 8)) != 0)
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
    let mut heaps: Vec<BinaryHeap<Reverse<Hit>>> =
        forms.iter().map(|_| BinaryHeap::new()).collect();
    let mut groups: Vec<BTreeMap<Score, u64>> = forms.iter().map(|_| BTreeMap::new()).collect();
    for (segment, fields) in state.searcher.segment_readers().iter().zip(&state.fields) {
        let alive = segment.alive_bitset();
        let mut streams = Vec::new();
        for (index, (text, count)) in terms.iter().enumerate() {
            let term = Term::from_field_text(field, text);
            let idf = ((population as f64 - *count as f64 + 0.5) / (*count as f64 + 0.5)).ln();
            let idf = if idf <= 0.0 { IDF_FLOOR } else { idf };
            if let Some(postings) = fields
                .inverted
                .read_postings(&term, IndexRecordOption::WithFreqs)
                .map_err(error)?
            {
                streams.push((index, postings, idf));
            }
        }
        let mut values = vec![vec![0.0f64; 4096]; terms.len()];
        let mut eligibility = vec![0u8; 4096];
        let mut norms = vec![0.0f64; 4096];
        let mut scores = vec![0.0f64; 4096];
        let mut touched = Vec::with_capacity(4096);
        loop {
            let first = streams
                .iter()
                .map(|(_, p, _)| p.doc())
                .min()
                .unwrap_or(TERMINATED);
            if first == TERMINATED {
                break;
            }
            let start = first / 4096 * 4096;
            let end = (start + 4096).min(segment.max_doc());
            eligibility.fill(0);
            touched.clear();
            for (index, postings, idf) in &mut streams {
                while postings.doc() < end {
                    let doc = postings.doc();
                    let offset = (doc - start) as usize;
                    if eligibility[offset] == 0 {
                        let atom = fields
                            .atom
                            .first(doc)
                            .ok_or_else(|| invalid("lexical atom identity is missing"))?;
                        eligibility[offset] =
                            if alive.is_none_or(|a| a.is_alive(doc)) && masks.contains(atom) {
                                1
                            } else {
                                2
                            };
                        if eligibility[offset] == 1 {
                            touched.push(offset);
                            if average == 0.0 {
                                return Err(invalid("lexical tokens have zero average length"));
                            }
                            let length = fields
                                .length
                                .first(doc)
                                .ok_or_else(|| invalid("lexical length is missing"))?;
                            norms[offset] = K1 * (1.0 - B + B * length as f64 / average);
                        }
                    }
                    if eligibility[offset] == 1 {
                        let tf = postings.term_freq() as f64;
                        values[*index][offset] = *idf * ((tf * (K1 + 1.0)) / (tf + norms[offset]));
                    }
                    postings.advance();
                }
            }
            touched.sort_unstable();
            for (form, indices) in form_terms.iter().enumerate() {
                for &offset in &touched {
                    scores[offset] = 0.0;
                }
                for &index in indices {
                    for &offset in &touched {
                        scores[offset] += values[index][offset];
                    }
                }
                for &offset in &touched {
                    let score = scores[offset];
                    if score <= 0.0 {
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
                        atom: fields
                            .atom
                            .first(doc)
                            .ok_or_else(|| invalid("lexical atom identity is missing"))?,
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
            for value in &mut values {
                for &offset in &touched {
                    value[offset] = 0.0;
                }
            }
        }
    }
    let mut output = Vec::new();
    for (form, mut heap) in heaps.into_iter().enumerate() {
        let entries: Vec<_> = heap.iter().map(|h| h.0.clone()).collect();
        for hit in &entries {
            if entries
                .iter()
                .filter(|other| same_group(hit, other))
                .count()
                > 1
            {
                resolve_group(state, &mut heap, hit)?;
            }
        }
        let mut entries: Vec<_> = heap.into_iter().map(|h| h.0).collect();
        entries.sort_by(|a, b| b.cmp(a));
        // Peers already nominated by dense retrieval receive the same lexical
        // contribution as a returned member of their complete cutoff tie.
        // This adds no new candidate identity and retains no population-sized map.
        if let Some(cutoff) = entries.last().map(|hit| hit.score) {
            let selected: HashSet<_> = entries.iter().map(|hit| hit.atom).collect();
            entries.extend(
                peers[form]
                    .drain(..)
                    .filter(|hit| hit.score >= cutoff && !selected.contains(&hit.atom)),
            );
        }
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
