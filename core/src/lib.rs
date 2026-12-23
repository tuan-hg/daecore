//! Native search work and decoder confinement; Python retains transaction, eligibility and key ownership.
use pyo3::prelude::*;

#[cfg(windows)]
mod decoder;
#[cfg(target_os = "linux")]
mod decoder_linux;
#[cfg(target_os = "macos")]
mod decoder_macos;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod decoder_posix;
mod directory;
mod hamming;
mod index;
mod membership;
mod scoring;
mod segment;
mod tokenizer;
mod vocabulary;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(windows)]
    decoder::register(module)?;
    #[cfg(target_os = "linux")]
    decoder_linux::register(module)?;
    #[cfg(target_os = "macos")]
    decoder_macos::register(module)?;
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    decoder_posix::register(module)?;
    module.add("BLOCK_ROWS", membership::ROWS)?;
    module.add("SWEEP_THREADS_MAX", hamming::MAX_THREADS)?;
    module.add(
        "LexicalIndexError",
        module.py().get_type::<index::LexicalIndexError>(),
    )?;
    module.add_class::<tokenizer::Tokenizer>()?;
    module.add_function(wrap_pyfunction!(tokenizer::open_tokenizer, module)?)?;
    module.add_class::<vocabulary::Vocabulary>()?;
    module.add_class::<index::Reader>()?;
    module.add_class::<index::Writer>()?;
    module.add_function(wrap_pyfunction!(scoring::ranking_policy, module)?)?;
    module.add_function(wrap_pyfunction!(hamming::hamming_distances, module)?)?;
    Ok(())
}
