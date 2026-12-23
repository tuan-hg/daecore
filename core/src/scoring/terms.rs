//! The distinct words of one search, and what each can add to a score.
use pyo3::PyResult;
use tantivy::Term;
use tantivy::schema::Field;

use crate::index::invalid;

pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;
pub const IDF_FLOOR: f64 = 1e-6;

fn idf(population: u64, count: u64) -> f64 {
    let idf = ((population as f64 - count as f64 + 0.5) / (count as f64 + 0.5)).ln();
    if idf <= 0.0 { IDF_FLOOR } else { idf }
}

#[inline]
pub fn contribution(weight: f64, tf: u32, norm: f64) -> f64 {
    let tf = tf as f64;
    weight * ((tf * (K1 + 1.0)) / (tf + norm))
}

pub struct Terms {
    pub keys: Vec<Term>,
    pub counts: Vec<u64>,
    pub weights: Vec<f64>,
    /// What each term's contribution always stays below: `tf * (k1 + 1) / (tf + norm) < k1 + 1`,
    /// because every length norm is positive.
    pub bounds: Vec<f64>,
    /// Each form's terms in the order their contributions are added, which decides the last bits of a score.
    pub forms: Vec<Vec<usize>>,
    /// Each form's terms, the smallest bound first.
    pub lightest: Vec<Vec<usize>>,
    pub average: f64,
}

impl Terms {
    pub fn new(forms: &[Vec<(String, u64)>], field: Field, population: u64, average: f64) -> PyResult<Self> {
        let mut terms = Self {
            keys: Vec::new(),
            counts: Vec::new(),
            weights: Vec::new(),
            bounds: Vec::new(),
            forms: Vec::with_capacity(forms.len()),
            lightest: Vec::with_capacity(forms.len()),
            average,
        };
        for form in forms {
            let mut indices = Vec::with_capacity(form.len());
            for (text, count) in form {
                if *count > population {
                    return Err(invalid("lexical term count exceeds the population"));
                }
                let index = terms.index(Term::from_field_text(field, text), *count)?;
                if !indices.contains(&index) {
                    indices.push(index);
                }
            }
            terms.forms.push(indices);
        }
        terms.weights = terms.counts.iter().map(|&count| idf(population, count)).collect();
        terms.bounds = terms.weights.iter().map(|weight| weight * (K1 + 1.0)).collect();
        for form in &terms.forms {
            let mut order = form.clone();
            order.sort_by(|&a, &b| terms.bounds[a].total_cmp(&terms.bounds[b]));
            terms.lightest.push(order);
        }
        Ok(terms)
    }

    fn index(&mut self, key: Term, count: u64) -> PyResult<usize> {
        let index = self.keys.iter().position(|known| *known == key).unwrap_or(self.keys.len());
        if index == self.keys.len() {
            self.keys.push(key);
            self.counts.push(count);
        }
        if self.counts[index] != count {
            return Err(invalid("inconsistent lexical term counts"));
        }
        Ok(index)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn norm(&self, length: u64) -> f64 {
        K1 * (1.0 - B + B * length as f64 / self.average)
    }
}
