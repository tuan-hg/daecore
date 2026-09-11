//! Native lexical work; Python retains transaction, eligibility and key ownership.
use pyo3::prelude::*;

mod directory;
mod index;
mod membership;
mod scoring;
mod tokenizer;

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("BLOCK_ROWS", membership::ROWS)?;
    module.add(
        "LexicalIndexError",
        module.py().get_type::<index::LexicalIndexError>(),
    )?;
    module.add_class::<tokenizer::Tokenizer>()?;
    module.add_function(wrap_pyfunction!(tokenizer::open_tokenizer, module)?)?;
    module.add_class::<index::Reader>()?;
    module.add_function(wrap_pyfunction!(index::apply, module)?)?;
    module.add_function(wrap_pyfunction!(scoring::ranking_policy, module)?)?;
    Ok(())
}
