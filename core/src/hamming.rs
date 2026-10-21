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
use rayon::prelude::*;

/// Rows per parallel task: large enough to amortize scheduling, small enough
/// that a 65,536-row block splits across every worker. A block with no more
/// cells than one task runs on the calling thread.
const CHUNK_ROWS: usize = 2048;
/// Exported to Python, which clamps its sweep width to the same cap.
pub const MAX_THREADS: usize = 64;

static POOL: OnceLock<Mutex<Option<(usize, Arc<rayon::ThreadPool>)>>> = OnceLock::new();

/// The shared pool sized for `threads`, rebuilt when the size changes. The
/// lock guards only the handle, so concurrent sweeps share the pool instead
/// of queueing on it, and a poisoned lock still yields its usable handle.
fn pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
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

#[inline]
fn row_distance(row: &[u8], query: &[u64]) -> u64 {
    let mut total = 0u64;
    for (bytes, q) in row.chunks_exact(8).zip(query) {
        let word = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        total += (word ^ q).count_ones() as u64;
    }
    total
}

/// Distances for the cells `first..` of the form-major result, one
/// little-endian u64 per eight bytes of `out`.
fn task(codes: &[u8], width: usize, queries: &[Vec<u64>], first: usize, out: &mut [u8]) {
    let rows = codes.len() / width;
    // A task may cross a form boundary. Divide once at its start, then
    // advance counters instead of dividing for every scored row.
    let (mut form, mut row) = (first / rows, first % rows);
    for slot in out.chunks_exact_mut(8) {
        let distance = row_distance(&codes[row * width..(row + 1) * width], &queries[form]);
        slot.copy_from_slice(&distance.to_le_bytes());
        row += 1;
        if row == rows {
            row = 0;
            form += 1;
        }
    }
}

fn distances_into(codes: &[u8], width: usize, queries: &[Vec<u64>], output: &mut [u8], parallel: bool) {
    let bytes = CHUNK_ROWS * 8;
    if parallel {
        output
            .par_chunks_mut(bytes)
            .enumerate()
            .for_each(|(chunk, out)| task(codes, width, queries, chunk * CHUNK_ROWS, out));
    } else {
        output
            .chunks_mut(bytes)
            .enumerate()
            .for_each(|(chunk, out)| task(codes, width, queries, chunk * CHUNK_ROWS, out));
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
    if width == 0 || width % 8 != 0 {
        return Err(PyValueError::new_err("sign-code width must be a positive multiple of eight bytes"));
    }
    let total = codes.len();
    if total % width != 0 || queries.is_empty() || queries.len() % width != 0 {
        return Err(PyValueError::new_err("sign codes and queries must be whole rows of the same width"));
    }
    if threads == 0 || threads > MAX_THREADS {
        return Err(PyValueError::new_err(format!(
            "sign-code threads must be between one and {MAX_THREADS}"
        )));
    }
    let rows = total / width;
    let forms = queries.len() / width;
    let query_words: Vec<Vec<u64>> = queries
        .chunks_exact(width)
        .map(|form| {
            form.chunks_exact(8)
                .map(|bytes| {
                    u64::from_le_bytes([
                        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                    ])
                })
                .collect()
        })
        .collect();
    let cells = rows.checked_mul(forms)
        .ok_or_else(|| PyValueError::new_err("sign-code result is too large"))?;
    let output_bytes = cells.checked_mul(8)
        .ok_or_else(|| PyValueError::new_err("sign-code result is too large"))?;
    if cells == 0 {
        return Ok(PyBytes::new(py, &[]));
    }
    // PyO3 borrows &[u8] only from immutable Python bytes, which remain alive
    // through this call. No mutable buffer can race a detached worker.
    let pool = if cells > CHUNK_ROWS && threads > 1 { Some(pool(threads)?) } else { None };
    // The result is computed in the bytes object itself: one allocation, no
    // copy, and the interpreter released while the sweep runs.
    PyBytes::new_with(py, output_bytes, |output| {
        py.detach(|| match &pool {
            Some(pool) => pool.install(|| distances_into(codes, width, &query_words, output, true)),
            None => distances_into(codes, width, &query_words, output, false),
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(output: &[u8], index: usize) -> u64 {
        u64::from_le_bytes(output[index * 8..index * 8 + 8].try_into().unwrap())
    }

    #[test]
    fn matches_a_scalar_count_on_both_paths() {
        let width = 96;
        let rows = 5000;
        let mut codes = vec![0u8; rows * width];
        for (index, byte) in codes.iter_mut().enumerate() {
            *byte = (index as u32).wrapping_mul(2654435761).to_le_bytes()[1];
        }
        let queries: Vec<Vec<u64>> = (0..3)
            .map(|form| (0..width / 8).map(|word| (form as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) ^ word as u64).collect())
            .collect();
        let mut serial = vec![0u8; rows * 3 * 8];
        distances_into(&codes, width, &queries, &mut serial, false);
        let mut parallel = vec![0u8; rows * 3 * 8];
        distances_into(&codes, width, &queries, &mut parallel, true);
        for form in 0..3 {
            for row in 0..rows {
                let mut expected = 0u64;
                for word in 0..width / 8 {
                    let mut bytes = [0u8; 8];
                    bytes.copy_from_slice(&codes[row * width + word * 8..row * width + word * 8 + 8]);
                    expected += (u64::from_le_bytes(bytes) ^ queries[form][word]).count_ones() as u64;
                }
                assert_eq!(cell(&serial, form * rows + row), expected);
                assert_eq!(cell(&parallel, form * rows + row), expected);
            }
        }
    }
}
