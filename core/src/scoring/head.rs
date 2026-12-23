//! The best documents of one form, with the tie counts their ranks need.
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::ops::Bound;

use pyo3::PyResult;

use crate::index::State;

/// Atom, score and rank, where equal scores share the average of their places.
pub type Ranked = (u64, f64, f64);

#[derive(Clone, Copy)]
pub struct Score(pub f64);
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

#[derive(Clone)]
pub struct Hit {
    pub atom: u64,
    pub score: f64,
    pub prefix: u64,
    /// Read only when two hits share both score and prefix.
    pub hash: Option<[u8; 32]>,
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
        self.by_prefix(other)
            .then_with(|| other.hash.cmp(&self.hash))
            .then_with(|| other.atom.cmp(&self.atom))
    }
}

impl Hit {
    /// The order that needs no full hash.
    fn by_prefix(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score).then_with(|| other.prefix.cmp(&self.prefix))
    }

    fn ties(&self, other: &Self) -> bool {
        self.score == other.score && self.prefix == other.prefix
    }

    fn read_hash(&mut self, state: &State) -> PyResult<()> {
        if self.hash.is_none() {
            self.hash = Some(state.full_hash(self.atom)?);
        }
        Ok(())
    }
}

pub struct Head<'a> {
    state: &'a State,
    /// Atoms of the other search lane, which get their rank here even past the limit when they tie with the cutoff.
    watched: &'a HashSet<u64>,
    limit: usize,
    /// A score the final cutoff is known to reach.
    floor: f64,
    hits: BinaryHeap<Reverse<Hit>>,
    /// How many documents have each of the best scores.
    counts: BTreeMap<Score, u64>,
    peers: Vec<Hit>,
}

impl<'a> Head<'a> {
    pub fn new(state: &'a State, watched: &'a HashSet<u64>, limit: usize, floor: f64) -> Self {
        Self { state, watched, limit, floor, hits: BinaryHeap::new(), counts: BTreeMap::new(), peers: Vec::new() }
    }

    fn worst(&self) -> Option<&Hit> {
        self.hits.peek().map(|worst| &worst.0)
    }

    /// The worst retained score once the head is full.
    fn cutoff(&self) -> f64 {
        match self.worst() {
            Some(worst) if self.hits.len() >= self.limit => worst.score,
            _ => f64::NEG_INFINITY,
        }
    }

    /// No document that stays at or below this can change the result.
    pub fn threshold(&self) -> f64 {
        self.cutoff().max(self.floor)
    }

    /// Below the retained cutoff nothing about the result can change: the
    /// head, its tie counts and peer credit all use scores at or above that
    /// cutoff, which never falls.
    pub fn admits(&self, score: f64) -> bool {
        score > 0.0 && score >= self.cutoff()
    }

    /// Take one admitted document.
    pub fn offer(&mut self, hit: Hit) -> PyResult<()> {
        self.count(Score(hit.score));
        if self.watched.contains(&hit.atom) {
            self.peers.push(hit.clone());
        }
        self.retain(hit)
    }

    fn count(&mut self, score: Score) {
        if let Some(count) = self.counts.get_mut(&score) {
            *count += 1;
            return;
        }
        let full = self.counts.len() >= self.limit;
        if full && self.counts.first_key_value().is_some_and(|(lowest, _)| score < *lowest) {
            return;
        }
        self.counts.insert(score, 1);
        if full {
            self.counts.pop_first();
        }
    }

    fn retain(&mut self, mut hit: Hit) -> PyResult<()> {
        let worst = match self.worst() {
            Some(worst) if self.hits.len() >= self.limit => worst.clone(),
            _ => {
                self.hits.push(Reverse(hit));
                return Ok(());
            }
        };
        let order = hit.by_prefix(&worst);
        if order == Ordering::Less {
            return Ok(());
        }
        // Never discard an unresolved prefix collision. Resolve just that small
        // group against full hashes, including a tied incoming candidate.
        if order == Ordering::Equal || self.hits.iter().filter(|held| held.0.ties(&worst)).count() > 1 {
            self.resolve(&worst)?;
        }
        if order == Ordering::Equal {
            hit.read_hash(self.state)?;
        }
        if let Some(mut worst) = self.hits.peek_mut()
            && hit > worst.0
        {
            *worst = Reverse(hit);
        }
        Ok(())
    }

    fn resolve(&mut self, member: &Hit) -> PyResult<()> {
        let mut hits = std::mem::take(&mut self.hits).into_vec();
        for hit in hits.iter_mut().filter(|hit| hit.0.ties(member)) {
            hit.0.read_hash(self.state)?;
        }
        self.hits = BinaryHeap::from(hits);
        Ok(())
    }

    pub fn finish(mut self) -> PyResult<Vec<Ranked>> {
        self.credit_peers();
        let mut hits: Vec<_> = self.hits.into_iter().map(|hit| hit.0).collect();
        hits.sort_by(|a, b| b.by_prefix(a));
        for group in hits.chunk_by_mut(|a, b| a.ties(b)).filter(|group| group.len() > 1) {
            for hit in group {
                hit.read_hash(self.state)?;
            }
        }
        hits.sort_by(|a, b| b.cmp(a));
        Ok(hits.iter().map(|hit| (hit.atom, hit.score, rank(&self.counts, hit.score))).collect())
    }

    /// Watched documents at the cutoff receive the complete tie's credit. They
    /// go through the same full-hash order as the retained head; a prefix
    /// collision must never fall back to insertion order.
    fn credit_peers(&mut self) {
        let Some(cutoff) = self.worst().map(|worst| worst.score) else { return };
        let held: HashSet<_> = self.hits.iter().map(|hit| hit.0.atom).collect();
        let peers = std::mem::take(&mut self.peers);
        self.hits.extend(peers.into_iter().filter(|hit| hit.score >= cutoff && !held.contains(&hit.atom)).map(Reverse));
    }
}

fn rank(counts: &BTreeMap<Score, u64>, score: f64) -> f64 {
    let key = Score(score);
    let above: u64 = counts.range((Bound::Excluded(key), Bound::Unbounded)).map(|(_, count)| count).sum();
    above as f64 + (counts[&key] + 1) as f64 / 2.0
}
