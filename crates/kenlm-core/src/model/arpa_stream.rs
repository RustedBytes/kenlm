//! Reads ARPA files once from start to end, without keeping their n-grams.
//!
//! This supports only files as tools write them: orders are complete and
//! ascending, and every word has a unigram. It reports all others as irregular,
//! and [`Model`] has to read them.

use std::fs;
use std::io::BufRead;
use std::path::Path;

use crate::model::arpa::parse_ngram;
use crate::model::binary::shared::{
    PROBING_VOCAB_ENTRY_SIZE, open_arpa_reader, parse_count_line, parse_section_header,
    probing_buckets, read_u32,
};
use crate::model::binary::types::Buckets;
use crate::model::entry::Entry;
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;
use crate::model::language_model::Model;
use crate::model::vocabulary::UNK;
use crate::text::ARPA_SEPARATORS;

/// What the writers of binary files need to know about a model.
pub(crate) trait NGramSource {
    /// The number of n-grams of every order from bigrams on.
    fn counts(&self) -> &[u64];

    /// Passes the word ids and scores of all n-grams of one order to `callback`.
    ///
    /// Orders have to be requested once each, from bigrams on.
    fn for_each(
        &mut self,
        order: usize,
        callback: impl FnMut(&[u32], Entry) -> Result<()>,
    ) -> Result<()>;
}

/// The words of a model by id, starting with `<unk>`, and their scores.
#[derive(Debug)]
pub(crate) struct Unigrams<'a> {
    pub(crate) words: Vec<&'a str>,
    /// Probabilities and backoffs.
    pub(crate) weights: Vec<(f32, f32)>,
}

impl<'a> Unigrams<'a> {
    pub(crate) fn of_model(model: &'a Model) -> Self {
        let words = model.ngrams.vocabulary_words();
        let weights = (0..words.len() as u32)
            .map(|id| match model.ngrams.get(&[id]) {
                Some(entry) => (entry.prob, entry.backoff_or_zero()),
                None => (model.unknown_missing_logprob, 0.0),
            })
            .collect();
        Self {
            words: words.iter().map(String::as_str).collect(),
            weights,
        }
    }
}

/// The error for files that only [`Model`] can read, or can explain.
fn irregular() -> KenlmError {
    KenlmError::InvalidArpa {
        line: 0,
        message: "the file cannot be converted while reading it".to_owned(),
    }
}

/// The unigrams of an ARPA file.
pub(crate) struct ArpaUnigrams {
    /// All words by id, each followed by NUL.
    text: String,
    weights: Vec<(f32, f32)>,
}

impl ArpaUnigrams {
    pub(crate) fn view(&self) -> Unigrams<'_> {
        Unigrams {
            words: self.text.split_terminator('\0').collect(),
            weights: self.weights.clone(),
        }
    }
}

/// An ARPA file whose unigrams have been read.
pub(crate) struct ArpaStream {
    lines: Lines,
    counts: Vec<u64>,
    vocabulary: HashedWords,
    ids: Vec<u32>,
}

impl ArpaStream {
    /// Reads up to the end of the unigrams.
    pub(crate) fn open(path: &Path, unknown_prob: f32) -> Result<(Self, ArpaUnigrams)> {
        let file_size = fs::metadata(path)?.len();
        let mut lines = Lines {
            reader: open_arpa_reader(path)?,
            line: String::new(),
        };
        if lines.next()? != "\\data\\" {
            return Err(irregular());
        }
        let mut counts = Vec::new();
        loop {
            let line = lines.next()?;
            match parse_count_line(line) {
                Ok(Some((order, count))) if order == counts.len() + 1 && count > 0 => {
                    counts.push(count as u64);
                }
                Ok(None) if parse_section_header(line) == Some(1) => break,
                _ => return Err(irregular()),
            }
        }
        // Memory is reserved for these counts, so a corrupt header must not be
        // believed. A line has at least four bytes before compression.
        let compressed = path.extension().is_some_and(|extension| {
            ["gz", "bz2", "xz", "zst", "zstd"]
                .iter()
                .any(|e| extension == *e)
        });
        let limit = if compressed {
            file_size.saturating_mul(8)
        } else {
            file_size / 4
        };
        let total = counts
            .iter()
            .try_fold(0_u64, |total, count| total.checked_add(*count));
        let (Some(words), true) = (counts.first(), total.is_some_and(|total| total <= limit))
        else {
            return Err(irregular());
        };
        // The ids need 32 bits, and `<unk>` may be missing.
        if *words >= u64::from(u32::MAX) {
            return Err(irregular());
        }

        let words = *words;
        let mut unigrams = ArpaUnigrams {
            text: format!("{UNK}\0"),
            weights: Vec::with_capacity(words as usize + 1),
        };
        unigrams.weights.push((unknown_prob, 0.0));
        let mut vocabulary = HashedWords::new(words)?;
        let mut has_unk = false;
        let mut ids = Vec::new();
        for _ in 0..words {
            let mut unknown = false;
            let next = unigrams.weights.len() as u32;
            let text = &mut unigrams.text;
            let entry = parse_ngram(lines.next()?, 1, &mut ids, |word| {
                if word == UNK {
                    unknown = true;
                    return Some(0);
                }
                if word.contains('\0') || !vocabulary.insert(word, next) {
                    return None;
                }
                text.push_str(word);
                text.push('\0');
                Some(next)
            })
            .map_err(|_| irregular())?;
            let weights = (entry.prob, entry.backoff_or_zero());
            if !unknown {
                unigrams.weights.push(weights);
            } else if has_unk {
                return Err(irregular());
            } else {
                has_unk = true;
                unigrams.weights[0] = weights;
            }
        }
        let stream = Self {
            lines,
            counts,
            vocabulary,
            ids,
        };
        Ok((stream, unigrams))
    }

    pub(crate) fn order(&self) -> usize {
        self.counts.len()
    }

    /// Checks that nothing follows the last n-gram.
    pub(crate) fn finish(mut self) -> Result<()> {
        if self.lines.next()? == "\\end\\" {
            Ok(())
        } else {
            Err(irregular())
        }
    }
}

impl NGramSource for ArpaStream {
    fn counts(&self) -> &[u64] {
        &self.counts[1..]
    }

    fn for_each(
        &mut self,
        order: usize,
        mut callback: impl FnMut(&[u32], Entry) -> Result<()>,
    ) -> Result<()> {
        if parse_section_header(self.lines.next()?) != Some(order) {
            return Err(irregular());
        }
        for _ in 0..self.counts[order - 1] {
            let vocabulary = &self.vocabulary;
            let entry = parse_ngram(self.lines.next()?, order, &mut self.ids, |word| {
                vocabulary.get(word)
            })
            .map_err(|_| irregular())?;
            callback(&self.ids, entry)?;
        }
        Ok(())
    }
}

/// The lines that are not empty, without separators at their ends.
struct Lines {
    reader: Box<dyn BufRead>,
    line: String,
}

impl Lines {
    fn next(&mut self) -> Result<&str> {
        loop {
            self.line.clear();
            if self.reader.read_line(&mut self.line)? == 0 {
                return Err(irregular());
            }
            if !self.line.trim_matches(ARPA_SEPARATORS).is_empty() {
                return Ok(self.line.trim_matches(ARPA_SEPARATORS));
            }
        }
    }
}

/// Word ids by hash, without the words. This is the table of probing models.
struct HashedWords {
    table: Vec<u8>,
    buckets: Buckets,
}

impl HashedWords {
    fn new(words: u64) -> Result<Self> {
        let size = probing_buckets(words, 1.5)? as usize * PROBING_VOCAB_ENTRY_SIZE;
        Ok(Self {
            table: vec![0; size],
            buckets: Buckets::new(size, PROBING_VOCAB_ENTRY_SIZE)?,
        })
    }

    /// Returns whether the word is new and has a usable hash.
    fn insert(&mut self, word: &str, id: u32) -> bool {
        let key = murmur_hash64a(word.as_bytes(), 0);
        let Some((offset, false)) = self
            .buckets
            .find_slot::<PROBING_VOCAB_ENTRY_SIZE>(&self.table, key)
        else {
            return false;
        };
        self.table[offset..offset + 8].copy_from_slice(&key.to_le_bytes());
        self.table[offset + 8..offset + 12].copy_from_slice(&id.to_le_bytes());
        true
    }

    fn get(&self, word: &str) -> Option<u32> {
        let key = murmur_hash64a(word.as_bytes(), 0);
        match self
            .buckets
            .find::<PROBING_VOCAB_ENTRY_SIZE>(&self.table, key)
        {
            Some(entry) => read_u32(entry, 8),
            None => (word == UNK).then_some(0),
        }
    }
}
