//! Exact Hamming distances between packed sign codes and query codes.
//!
//! One pass per row: XOR, population count and the row sum happen in
//! registers, so the code block is read once per query form instead of the
//! three passes and two temporaries of the array chain it replaces. Distances
//! are exact integers; the result matches that chain bit for bit and is
//! written straight into the bytes object Python receives.
use std::sync::{Arc, Mutex, OnceLock};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::ThreadPool;
use rayon::prelude::*;

/// Rows per parallel task: large enough to amortize scheduling, small enough
/// that a 65,536-row block splits across every worker. A block with no more
/// cells than one task runs on the calling thread.
const CHUNK_ROWS: usize = 2048;
const WORD: usize = size_of::<u64>();
/// Exported to Python, which clamps its sweep width to the same cap.
pub const MAX_THREADS: usize = 64;

/// The last pool and its size.
type Pool = Mutex<Option<(usize, Arc<ThreadPool>)>>;
static POOL: OnceLock<Pool> = OnceLock::new();

/// The shared pool sized for `threads`, rebuilt when the size changes. The
/// lock guards only the handle, so concurrent sweeps share the pool instead
/// of queueing on it, and a poisoned lock still yields its usable handle.
fn pool(threads: usize) -> PyResult<Arc<ThreadPool>> {
    let cell = POOL.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some((size, pool)) = guard.as_ref()
        && *size == threads
    {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("daecore-codes-{index}"))
            .build()
            .map_err(|error| PyValueError::new_err(error.to_string()))?,
    );
    *guard = Some((threads, Arc::clone(&pool)));
    Ok(pool)
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u64> {
    bytes.as_chunks::<WORD>().0.iter().map(|word| u64::from_le_bytes(*word))
}

/// One block of codes against every form of a query.
struct Sweep<'a> {
    codes: &'a [u8],
    width: usize,
    queries: Vec<Vec<u64>>,
}

impl<'a> Sweep<'a> {
    fn new(codes: &'a [u8], width: usize, queries: &[u8]) -> PyResult<Self> {
        if width == 0 || !width.is_multiple_of(WORD) {
            return Err(PyValueError::new_err("sign-code width must be a positive multiple of eight bytes"));
        }
        let whole = |bytes: &[u8]| bytes.len().is_multiple_of(width);
        if queries.is_empty() || !whole(codes) || !whole(queries) {
            return Err(PyValueError::new_err("sign codes and queries must be whole rows of the same width"));
        }
        Ok(Self { codes, width, queries: queries.chunks_exact(width).map(|form| words(form).collect()).collect() })
    }

    /// One little-endian u64 per form and row, form-major.
    fn output_bytes(&self) -> PyResult<usize> {
        (self.codes.len() / self.width)
            .checked_mul(self.queries.len())
            .and_then(|cells| cells.checked_mul(WORD))
            .ok_or_else(|| PyValueError::new_err("sign-code result is too large"))
    }

    /// Distances for the cells `first..` of the result.
    #[inline(always)]
    fn count(&self, first: usize, out: &mut [u8]) {
        let rows = self.codes.len() / self.width;
        // A task may cross a form boundary. Divide once at its start, then
        // advance counters instead of dividing for every scored row.
        let (mut form, mut row) = (first / rows, first % rows);
        for slot in out.as_chunks_mut::<WORD>().0 {
            let codes = &self.codes[row * self.width..(row + 1) * self.width];
            let differing = words(codes).zip(&self.queries[form]).map(|(code, query)| (code ^ query).count_ones() as u64);
            *slot = differing.sum::<u64>().to_le_bytes();
            row += 1;
            if row == rows {
                row = 0;
                form += 1;
            }
        }
    }

    /// The same loop with wider vectors. Core is built for the oldest x86-64
    /// processors, so the compiler may not assume them anywhere else.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    fn count_wide(&self, first: usize, out: &mut [u8]) {
        self.count(first, out);
    }

    fn task(&self, chunk: usize, out: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt") {
            // SAFETY: this processor has both features.
            return unsafe { self.count_wide(chunk * CHUNK_ROWS, out) };
        }
        self.count(chunk * CHUNK_ROWS, out);
    }

    fn run(&self, pool: Option<&ThreadPool>, output: &mut [u8]) {
        let bytes = CHUNK_ROWS * WORD;
        match pool {
            Some(pool) => pool.install(|| {
                output.par_chunks_mut(bytes).enumerate().for_each(|(chunk, out)| self.task(chunk, out));
            }),
            None => output.chunks_mut(bytes).enumerate().for_each(|(chunk, out)| self.task(chunk, out)),
        }
    }
}

/// Distances for every (form, row) pair as little-endian u64, form-major.
///
/// `codes` is immutable Python bytes of `rows * width` bytes and `queries`
/// holds `forms * width` bytes in the same packed layout; `width` is a
/// multiple of eight. `threads` bounds the worker pool for this call.
#[pyfunction]
pub fn hamming_distances<'py>(
    py: Python<'py>,
    codes: &[u8],
    width: usize,
    queries: &[u8],
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let sweep = Sweep::new(codes, width, queries)?;
    if !(1..=MAX_THREADS).contains(&threads) {
        return Err(PyValueError::new_err(format!("sign-code threads must be between one and {MAX_THREADS}")));
    }
    let output_bytes = sweep.output_bytes()?;
    if output_bytes == 0 {
        return Ok(PyBytes::new(py, &[]));
    }
    // PyO3 borrows &[u8] only from immutable Python bytes, which remain alive
    // through this call. No mutable buffer can race a detached worker.
    let several = threads > 1 && output_bytes > CHUNK_ROWS * WORD;
    let pool = several.then(|| pool(threads)).transpose()?;
    // The result is computed in the bytes object itself: one allocation, no
    // copy, and the interpreter released while the sweep runs.
    PyBytes::new_with(py, output_bytes, |output| {
        py.detach(|| sweep.run(pool.as_deref(), output));
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kernel and thread choice against a plain bit-by-bit count.
    #[test]
    fn every_kernel_matches_a_plain_count() {
        let bytes = |count: usize, seed: u32| -> Vec<u8> {
            (0..count as u32).map(|index| (index ^ seed).wrapping_mul(2654435761).to_le_bytes()[1]).collect()
        };
        for (rows, width) in [(5000, 96), (2049, 40), (3, 8)] {
            let (codes, queries) = (bytes(rows * width, 0), bytes(3 * width, 77));
            let expected: Vec<u8> = queries
                .chunks(width)
                .flat_map(|query| codes.chunks(width).map(move |code| (code, query)))
                .flat_map(|(code, query)| {
                    let bits = code.iter().zip(query).map(|(a, b)| (0..8).filter(|bit| (a ^ b) >> bit & 1 == 1).count());
                    (bits.sum::<usize>() as u64).to_le_bytes()
                })
                .collect();
            let sweep = Sweep::new(&codes, width, &queries).unwrap();
            let mut output = vec![0u8; expected.len()];
            sweep.run(None, &mut output);
            assert_eq!(output, expected);
            output.fill(0);
            sweep.run(Some(&*pool(3).unwrap()), &mut output);
            assert_eq!(output, expected);
            output.fill(0);
            sweep.count(0, &mut output);
            assert_eq!(output, expected);
        }
    }
}
