//! Native lexical work; Python retains transaction, eligibility and key ownership.
use pyo3::prelude::*;

#[cfg(windows)]
mod decoder;
mod directory;
mod hamming;
mod index;
mod membership;
mod scoring;
mod tokenizer;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(windows)]
    decoder::register(module)?;
    module.add("BLOCK_ROWS", membership::ROWS)?;
    module.add("SWEEP_THREADS_MAX", hamming::MAX_THREADS)?;
    module.add(
        "LexicalIndexError",
        module.py().get_type::<index::LexicalIndexError>(),
    )?;
    module.add_class::<tokenizer::Tokenizer>()?;
    module.add_function(wrap_pyfunction!(tokenizer::open_tokenizer, module)?)?;
    module.add_class::<index::Reader>()?;
    module.add_class::<index::Writer>()?;
    module.add_function(wrap_pyfunction!(scoring::ranking_policy, module)?)?;
    module.add_function(wrap_pyfunction!(hamming::hamming_distances, module)?)?;
    Ok(())
}
