//! The search model's vocabulary: it splits a text into the word pieces the model reads.
//!
//! It follows the byte-pair rules of one kind of Hugging Face `tokenizer.json` and gives the same ids and spans as the
//! `tokenizers` library. The library keeps about 70 MiB of maps for a vocabulary of 262,144 pieces. These tables take 6.
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyBytes;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{Value, json};

const SPACE: char = '\u{2581}'; // how the vocabulary writes a space
const ID_BITS: u32 = 18;
const RANK_BITS: u32 = 20;
const NONE: u32 = u32::MAX;

/// A string of the file, copied only if it holds an escape.
#[derive(Deserialize, PartialEq, Eq, Hash)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
struct File<'a> {
    #[serde(borrow)]
    added_tokens: Vec<Added<'a>>,
    padding: Value,
    normalizer: Value,
    pre_tokenizer: Value,
    post_processor: Value,
    #[serde(borrow)]
    model: Model<'a>,
}

#[derive(Deserialize)]
struct Added<'a> {
    id: u32,
    #[serde(borrow)]
    content: Text<'a>,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
}

#[derive(Deserialize)]
struct Model<'a> {
    r#type: String,
    dropout: Option<f32>,
    continuing_subword_prefix: Option<String>,
    end_of_word_suffix: Option<String>,
    byte_fallback: bool,
    ignore_merges: bool,
    #[serde(borrow)]
    vocab: HashMap<Text<'a>, u32>,
    #[serde(borrow)]
    merges: &'a RawValue,
}

fn require(met: bool, rule: &str) -> Result<(), String> {
    if met {
        Ok(())
    } else {
        Err(format!(
            "the vocabulary file does not follow this rule: {rule}"
        ))
    }
}

/// The pieces a model reads around a text and behind a short row.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Template {
    start: u32,
    end: u32,
    fill: u32,
}

impl File<'_> {
    /// Refuse every rule this reader would not follow.
    fn check(&self) -> Result<(), String> {
        let model = &self.model;
        require(
            model.r#type == "BPE" && model.dropout.is_none(),
            "pairs merge, and always the same way",
        )?;
        require(
            model.byte_fallback && !model.ignore_merges,
            "an unknown character becomes its bytes",
        )?;
        let affixes = [&model.continuing_subword_prefix, &model.end_of_word_suffix];
        require(
            affixes.iter().all(|affix| affix.is_none()),
            "no piece is marked as a start or an end",
        )?;
        require(
            model.vocab.values().all(|&id| id >> ID_BITS == 0),
            "at most 262,144 pieces",
        )?;
        let space = json!({"type": "Replace", "pattern": {"String": " "}, "content": SPACE});
        require(self.normalizer == space, "only spaces are rewritten")?;
        // The rewrite leaves no space to split at, so this rule never splits.
        let split = json!({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false});
        require(
            self.pre_tokenizer.is_null() || self.pre_tokenizer == split,
            "a text is split only at spaces",
        )?;
        let mut next = model.vocab.len() as u32;
        for added in &self.added_tokens {
            let changed = added.single_word || added.lstrip || added.rstrip || added.normalized;
            require(
                !(changed || added.content.0.is_empty()),
                "added pieces stand in the text as they are",
            )?;
            // The library numbers them itself, whatever the file says.
            let id = model.vocab.get(&added.content).copied().unwrap_or_else(|| {
                next += 1;
                next - 1
            });
            require(
                added.id == id,
                "added pieces are numbered in order after the others",
            )?;
        }
        Ok(())
    }

    fn template(&self) -> Result<Template, String> {
        let number = |value: &Value| value.as_u64().and_then(|id| u32::try_from(id).ok());
        let single = &self.post_processor["single"];
        let id = |at: usize| {
            let name = single[at]["SpecialToken"]["id"].as_str()?;
            let ids = self.post_processor["special_tokens"][name]["ids"].as_array()?;
            if ids.len() == 1 {
                number(&ids[0])
            } else {
                None
            }
        };
        let shape =
            single.as_array().map(Vec::len) == Some(3) && single[1]["Sequence"]["id"] == "A";
        require(
            shape && self.padding["direction"] == "Right",
            "a text has one piece on each side and is filled on the right",
        )?;
        let found = (id(0), id(2), number(&self.padding["pad_id"]));
        let (Some(start), Some(end), Some(fill)) = found else {
            return Err("the vocabulary file does not name the pieces around a text".into());
        };
        Ok(Template { start, end, fill })
    }
}

struct Tables {
    template: Template,
    /// Pieces of one character by code point, for ASCII and for the rest.
    ascii: [u32; 128],
    chars: Vec<(u32, u32)>,
    /// What stands for each byte of a character that has no piece.
    bytes: Vec<u32>,
    /// Where the pairs of each left piece begin. One more entry ends the last.
    rows: Vec<u32>,
    /// Right piece, rank and merged piece in one number, sorted within a row.
    pairs: Vec<u64>,
    /// Pieces found in the text before any merge, sorted, and which of them start with each byte.
    added: Vec<(String, u32)>,
    added_from: Vec<(u32, u32)>,
}

impl Tables {
    fn read(raw: &[u8]) -> Result<Self, String> {
        let file: File = serde_json::from_slice(raw).map_err(|error| error.to_string())?;
        file.check()?;
        let template = file.template()?;
        let (ascii, chars) = letters(&file.model);
        let byte = |byte: u32| {
            file.model
                .vocab
                .get(&Text(format!("<0x{byte:02X}>").into()))
                .copied()
        };
        let bytes = (0..256)
            .map(byte)
            .collect::<Option<_>>()
            .ok_or("the vocabulary file has no piece for some byte")?;
        let (rows, pairs) = merges(&file.model)?;

        let mut added: Vec<_> = file
            .added_tokens
            .into_iter()
            .map(|added| (added.content.0.into_owned(), added.id))
            .collect();
        added.sort_unstable();
        let mut added_from = vec![(0, 0); 256];
        for (at, (text, _)) in (0u32..).zip(&added) {
            let slot = &mut added_from[text.as_bytes()[0] as usize];
            *slot = (if slot.1 == 0 { at } else { slot.0 }, at + 1);
        }
        Ok(Self {
            template,
            ascii,
            chars,
            bytes,
            rows,
            pairs,
            added,
            added_from,
        })
    }

    fn letter(&self, letter: char) -> Option<u32> {
        let code = if letter == ' ' { SPACE } else { letter } as u32;
        match self.ascii.get(code as usize) {
            Some(&id) => (id != NONE).then_some(id),
            None => self
                .chars
                .binary_search_by_key(&code, |&(code, _)| code)
                .ok()
                .map(|at| self.chars[at].1),
        }
    }

    /// Rank and id of the piece two neighbours merge into.
    fn merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let row =
            &self.pairs[self.rows[left as usize] as usize..self.rows[left as usize + 1] as usize];
        let of = |pair: u64| (pair >> (RANK_BITS + ID_BITS)) as u32;
        let pair = *row.get(row.partition_point(|&pair| of(pair) < right))?;
        let low = |bits: u32, value: u64| (value & ((1 << bits) - 1)) as u32;
        (of(pair) == right).then(|| (low(RANK_BITS, pair >> ID_BITS), low(ID_BITS, pair)))
    }

    /// Bytes and id of the longest added piece at the start of ``text``.
    fn added_at(&self, text: &[u8]) -> Option<(usize, u32)> {
        let (from, to) = self.added_from[text[0] as usize];
        let (mut found, mut same) = (None, &self.added[from as usize..to as usize]);
        // All of ``same`` begin with the bytes read so far, so the one that ends here comes first.
        for depth in 1.. {
            if let Some((piece, id)) = same.first().filter(|(piece, _)| piece.len() == depth) {
                found = Some((piece.len(), *id));
                same = &same[1..];
            }
            let Some(&next) = text.get(depth).filter(|_| !same.is_empty()) else {
                break;
            };
            let first = same.partition_point(|(piece, _)| piece.as_bytes()[depth] < next);
            let last = same.partition_point(|(piece, _)| piece.as_bytes()[depth] <= next);
            same = &same[first..last];
        }
        found
    }

    fn split(&self, text: &str) -> Pieces {
        let (raw, mut pieces, mut work) = (text.as_bytes(), Pieces::default(), Work::default());
        let (mut plain, mut plain_char) = (0, 0); // where the text since the last added piece began
        let (mut at, mut at_char) = (0, 0);
        while at < raw.len() {
            if self.added_from[raw[at] as usize].1 > 0
                && let Some((size, id)) = self.added_at(&raw[at..])
            {
                work.merge(self, &text[plain..at], plain_char, &mut pieces);
                let letters = text[at..at + size].chars().count() as u32;
                pieces.push(id, at_char, at_char + letters);
                (at, at_char) = (at + size, at_char + letters);
                (plain, plain_char) = (at, at_char);
            } else {
                at += text[at..].chars().next().map_or(1, char::len_utf8);
                at_char += 1;
            }
        }
        work.merge(self, &text[plain..], plain_char, &mut pieces);
        pieces
    }
}

/// The pieces of one character: a table for ASCII and a sorted list for the rest.
fn letters(model: &Model) -> ([u32; 128], Vec<(u32, u32)>) {
    let (mut ascii, mut chars) = ([NONE; 128], Vec::new());
    for (Text(piece), &id) in &model.vocab {
        let mut letters = piece.chars();
        let (Some(letter), None) = (letters.next(), letters.next()) else {
            continue;
        };
        match ascii.get_mut(letter as usize) {
            Some(slot) => *slot = id,
            None => chars.push((letter as u32, id)),
        }
    }
    chars.sort_unstable();
    chars.shrink_to_fit();
    (ascii, chars)
}

/// Every pair that merges, by left piece. Read last and straight from the file, because it is most of it.
fn merges(model: &Model) -> Result<(Vec<u32>, Vec<u64>), String> {
    let listed: Vec<(Text, Text)> =
        serde_json::from_str(model.merges.get()).map_err(|error| error.to_string())?;
    require(listed.len() >> RANK_BITS == 0, "at most 1,048,576 pairs")?;
    let known = |piece: &Text| {
        model
            .vocab
            .get(piece)
            .copied()
            .ok_or("the vocabulary file merges an unknown piece")
    };
    let mut all = Vec::with_capacity(listed.len());
    for (rank, (left, right)) in (0u64..).zip(&listed) {
        let merged = Text(Cow::Owned([left.0.as_ref(), right.0.as_ref()].concat()));
        let pair = u64::from(known(right)?) << (RANK_BITS + ID_BITS)
            | rank << ID_BITS
            | u64::from(known(&merged)?);
        all.push((known(left)?, pair));
    }
    all.sort_unstable();
    let size = model.vocab.values().max().map_or(0, |&id| id as usize + 1);
    let mut rows = vec![0u32; size + 1];
    for &(left, _) in &all {
        rows[left as usize + 1] += 1;
    }
    for at in 0..size {
        rows[at + 1] += rows[at];
    }
    // Collected from a borrow, so that the longer list frees its memory.
    Ok((rows, all.iter().map(|&(_, pair)| pair).collect()))
}

/// Ids, and for each its first character and the one after its last.
#[derive(Default)]
struct Pieces {
    ids: Vec<u32>,
    spans: Vec<u32>,
}

impl Pieces {
    fn push(&mut self, id: u32, from: u32, to: u32) {
        self.ids.push(id);
        self.spans.extend([from, to]);
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    id: u32,
    /// Neighbours by position, NONE at an end. A symbol merged into its left neighbour has no id.
    left: u32,
    right: u32,
    from: u32,
    to: u32,
}

#[derive(Default)]
struct Work {
    symbols: Vec<Symbol>,
    /// Pairs that may merge: lowest rank first, then the leftmost.
    waiting: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

impl Work {
    fn merge(&mut self, tables: &Tables, text: &str, first: u32, pieces: &mut Pieces) {
        self.symbols.clear();
        for (at, letter) in (first..).zip(text.chars()) {
            match tables.letter(letter) {
                Some(id) => self.add(id, at),
                None => letter
                    .encode_utf8(&mut [0; 4])
                    .bytes()
                    .for_each(|byte| self.add(tables.bytes[byte as usize], at)),
            }
        }
        let Some(last) = self.symbols.last_mut() else {
            return;
        };
        last.right = NONE;
        for at in 0..self.symbols.len() as u32 {
            self.wait(tables, at);
        }
        while let Some(Reverse((_, at, id))) = self.waiting.pop() {
            self.join(tables, at, id);
        }
        let mut at = 0;
        while let Some(symbol) = self.symbols.get(at as usize) {
            pieces.push(symbol.id, symbol.from, symbol.to);
            at = symbol.right;
        }
    }

    fn add(&mut self, id: u32, at: u32) {
        let here = self.symbols.len() as u32;
        self.symbols.push(Symbol {
            id,
            left: here.wrapping_sub(1),
            right: here + 1,
            from: at,
            to: at + 1,
        });
    }

    /// Queue the pair of a symbol and its right neighbour, if it merges.
    fn wait(&mut self, tables: &Tables, at: u32) {
        let Some(&here) = self.symbols.get(at as usize) else {
            return;
        };
        let Some(next) = self.symbols.get(here.right as usize) else {
            return;
        };
        if let Some((rank, id)) = tables.merge(here.id, next.id) {
            self.waiting.push(Reverse((rank, at, id)));
        }
    }

    fn join(&mut self, tables: &Tables, at: u32, id: u32) {
        let here = self.symbols[at as usize];
        if here.id == NONE || here.right == NONE {
            return;
        }
        let next = self.symbols[here.right as usize];
        // The pair was queued earlier. It still counts if what stands here now makes the same piece, as in the library.
        if tables
            .merge(here.id, next.id)
            .is_none_or(|(_, now)| now != id)
        {
            return;
        }
        self.symbols[here.right as usize].id = NONE;
        self.symbols[at as usize] = Symbol {
            id,
            right: next.right,
            to: next.to,
            ..here
        };
        if let Some(after) = self.symbols.get_mut(next.right as usize) {
            after.left = at;
        }
        self.wait(tables, here.left);
        self.wait(tables, at);
    }
}

/// The search model's vocabulary, read from its own `tokenizer.json`.
#[pyclass(frozen)]
pub struct Vocabulary {
    tables: Tables,
}

fn native<'py>(py: Python<'py>, numbers: &[u32]) -> PyResult<Bound<'py, PyBytes>> {
    PyBytes::new_with(py, numbers.len() * 4, |bytes| {
        for (slot, number) in bytes.chunks_exact_mut(4).zip(numbers) {
            slot.copy_from_slice(&number.to_ne_bytes());
        }
        Ok(())
    })
}

#[pymethods]
impl Vocabulary {
    /// Refuse a file with rules this reader does not follow, rather than split differently.
    #[new]
    fn new(py: Python<'_>, tokenizer_json: &[u8]) -> PyResult<Self> {
        let tables = py
            .detach(|| Tables::read(tokenizer_json))
            .map_err(PyValueError::new_err)?;
        Ok(Self { tables })
    }

    /// The ids of the pieces before a text, after it, and behind a row that is shorter than its neighbours.
    #[getter]
    fn template(&self) -> (u32, u32, u32) {
        let Template { start, end, fill } = self.tables.template;
        (start, end, fill)
    }

    /// Ids and character spans of one text, each as an array of native 32-bit numbers, without the template.
    fn split<'py>(
        &self,
        py: Python<'py>,
        text: PyBackedStr,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let pieces = py.detach(|| self.tables.split(&text));
        Ok((native(py, &pieces.ids)?, native(py, &pieces.spans)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BYTES: u32 = 100; // id of the piece for byte 0

    /// Letters a, b and c, the space, one piece per byte, and merges whose rank does not follow their place.
    fn file() -> Value {
        let mut vocab = serde_json::Map::new();
        let pieces = ["<pad>", "<eos>", "<bos>", "a", "b", "c", "\u{2581}", "\n"];
        for (id, piece) in pieces
            .into_iter()
            .chain(["bc", "ab", "abc", "\u{2581}ab"])
            .enumerate()
        {
            vocab.insert(piece.into(), id.into());
        }
        for byte in 0..256 {
            vocab.insert(format!("<0x{byte:02X}>"), (BYTES + byte).into());
        }
        let added = |id: u32, content: &str| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                   "normalized": false, "special": true})
        };
        json!({
            "added_tokens": [added(1, "<eos>"), added(2, "<bos>"), added(268, "\n\n"), added(269, "\n\n\n")],
            "padding": {"strategy": "BatchLongest", "direction": "Right", "pad_id": 5},
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
            "pre_tokenizer": null,
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "<eos>", "type_id": 0}}],
                "special_tokens": {"<bos>": {"id": "<bos>", "ids": [2]}, "<eos>": {"id": "<eos>", "ids": [1]}},
            },
            "model": {
                "type": "BPE", "dropout": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "byte_fallback": true, "ignore_merges": false, "vocab": vocab,
                "merges": [["b", "c"], ["a", "b"], ["ab", "c"], ["\u{2581}", "ab"]],
            },
        })
    }

    fn read(file: &Value) -> Result<Tables, String> {
        Tables::read(file.to_string().as_bytes())
    }

    fn split(text: &str) -> (Vec<u32>, Vec<(u32, u32)>) {
        let pieces = read(&file()).unwrap().split(text);
        (
            pieces.ids,
            pieces
                .spans
                .chunks(2)
                .map(|span| (span[0], span[1]))
                .collect(),
        )
    }

    #[test]
    fn the_lowest_rank_merges_first_and_then_the_leftmost() {
        assert_eq!(split("abc"), (vec![3, 8], vec![(0, 1), (1, 3)]));
        assert_eq!(split("ab ab"), (vec![9, 11], vec![(0, 2), (2, 5)]));
        assert_eq!(split("bcab"), (vec![8, 9], vec![(0, 2), (2, 4)]));
        assert_eq!(split(""), (vec![], vec![]));
    }

    #[test]
    fn a_character_without_a_piece_becomes_its_bytes_at_one_place() {
        let (ids, spans) = split("a\u{e9}b");
        assert_eq!(ids, vec![3, BYTES + 0xC3, BYTES + 0xA9, 4]);
        assert_eq!(spans, vec![(0, 1), (1, 2), (1, 2), (2, 3)]);
    }

    #[test]
    fn the_longest_added_piece_is_taken_before_any_merge() {
        assert_eq!(
            split("a<eos>bc"),
            (vec![3, 1, 8], vec![(0, 1), (1, 6), (6, 8)])
        );
        // Four line ends: the piece of three, then the plain one. "<eo" is no piece, so it stays text.
        assert_eq!(split("\n\n\n\n"), (vec![269, 7], vec![(0, 3), (3, 4)]));
        assert_eq!(
            split("<eo").0,
            [b'<', b'e', b'o'].map(|byte| BYTES + u32::from(byte))
        );
    }

    #[test]
    fn a_file_with_another_rule_is_refused() {
        let template = read(&file()).map(|tables| tables.template);
        assert_eq!(
            template,
            Ok(Template {
                start: 2,
                end: 1,
                fill: 5
            })
        );
        for (place, value) in [
            ("/model/type", json!("Unigram")),
            ("/model/dropout", json!(0.1)),
            ("/model/byte_fallback", json!(false)),
            ("/model/ignore_merges", json!(true)),
            ("/model/end_of_word_suffix", json!("</w>")),
            ("/model/vocab/a", json!(1 << ID_BITS)),
            ("/model/merges/0/0", json!("unknown")),
            ("/padding", json!(null)),
            ("/padding/direction", json!("Left")),
            ("/normalizer", json!({"type": "NFC"})),
            ("/pre_tokenizer", json!({"type": "ByteLevel"})),
            ("/post_processor/single/0/SpecialToken/id", json!("<pad>")),
            ("/added_tokens/0/lstrip", json!(true)),
            ("/added_tokens/0/content", json!("")),
            ("/added_tokens/0/id", json!(2)),
            ("/added_tokens/3/id", json!(270)),
        ] {
            let mut changed = file();
            *changed.pointer_mut(place).unwrap() = value;
            assert!(read(&changed).is_err(), "{place}");
        }
    }
}
