//! Which passages a search may return, as bitmaps by block.
use pyo3::PyResult;
use pyo3::exceptions::PyValueError;

/// Kept sorted, so a run of nearby identities resolves against the block found last.
pub struct Masks {
    blocks: Vec<(u64, Vec<u8>)>,
    rows: u64,
    last: usize,
}

impl Masks {
    pub fn new(mut blocks: Vec<(u64, Vec<u8>)>, rows: u64) -> PyResult<Self> {
        let whole_bytes = rows != 0 && rows.is_multiple_of(8);
        if !whole_bytes || blocks.iter().any(|(_, data)| data.len() as u64 != rows / 8) {
            return Err(PyValueError::new_err("invalid lexical eligibility masks"));
        }
        blocks.sort_by_key(|(block, _)| *block);
        if blocks.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(PyValueError::new_err("duplicate lexical eligibility block"));
        }
        Ok(Self { blocks, rows, last: 0 })
    }

    pub fn contains(&mut self, atom: u64) -> bool {
        let block = atom / self.rows;
        if self.blocks.get(self.last).is_none_or(|(id, _)| *id != block) {
            match self.blocks.binary_search_by_key(&block, |(id, _)| *id) {
                Ok(position) => self.last = position,
                Err(_) => return false,
            }
        }
        let bits = &self.blocks[self.last].1;
        bits[((atom % self.rows) / 8) as usize] & (1 << (atom % 8)) != 0
    }
}
