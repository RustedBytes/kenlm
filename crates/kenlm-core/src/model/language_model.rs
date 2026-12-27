use crate::model::binary::types::{ProbingBinary, TrieBinary};
use crate::model::entry::NGramEntry;
use crate::model::error::{KenlmError, Result};
use crate::model::ngram_table::NGramTables;
use crate::model::vocabulary::Vocabulary;

/// An n-gram language model.
///
/// Load one with [`Model::load`]. A model never changes, so threads can share
/// it by reference or in an [`Arc`](std::sync::Arc).
///
/// Models from ARPA files hold all n-grams and can be written to any format.
/// Models from KenLM binary files are fast to load and need less memory, but
/// cannot be converted to other binary formats. Tries with vocabulary strings
/// still list their n-grams, so they can be written as ARPA, filtered and
/// interpolated.
#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) order: usize,
    /// Empty for KenLM binary models.
    pub(crate) ngrams: NGramTables,
    pub(crate) vocab: Vocabulary,
    pub(crate) has_unk: bool,
    pub(crate) unknown_missing_logprob: f32,
    pub(crate) probing: Option<ProbingBinary>,
    pub(crate) trie: Option<TrieBinary>,
}

impl Model {
    /// Length of the longest n-grams.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The words that the model knows.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Copies all n-grams, sorted by length and then by words.
    ///
    /// Models from KenLM tries give the n-grams of the trie, with quantized
    /// scores if the trie has them. Missing contexts of pruned n-grams appear
    /// with the scores that KenLM gave them.
    ///
    /// # Errors
    ///
    /// Fails for KenLM hash tables, which hold hashes instead of the words of
    /// n-grams, and for tries without vocabulary strings.
    pub fn ngrams(&self) -> Result<Vec<NGramEntry>> {
        let mut entries = if let Some(trie) = &self.trie {
            let words = trie.words(&self.vocab)?;
            let mut entries = Vec::new();
            trie.walk(|ids, log_prob, backoff| {
                // The trie starts from the last word and goes back.
                let words = ids
                    .iter()
                    .rev()
                    .map(|id| words.get(*id as usize).cloned())
                    .collect::<Option<Vec<_>>>()
                    .ok_or(KenlmError::InvalidBinaryHeader)?;
                entries.push(NGramEntry {
                    words,
                    log_prob,
                    // KenLM marks n-grams without extensions by the sign of 0.
                    backoff: backoff.filter(|backoff| *backoff != 0.0),
                });
                Ok(())
            })?;
            entries
        } else if self.probing.is_some() {
            return Err(KenlmError::UnsupportedBinaryLayout(
                "KenLM hash tables hold hashes instead of n-grams; start from the ARPA file or a trie"
                    .to_owned(),
            ));
        } else {
            self.ngrams
                .iter()
                .map(|(ids, entry)| NGramEntry {
                    words: self.ngrams.words_of(ids).cloned().collect(),
                    log_prob: entry.prob,
                    backoff: entry.backoff(),
                })
                .collect::<Vec<_>>()
        };
        entries.sort_by(|left, right| {
            left.words
                .len()
                .cmp(&right.words.len())
                .then_with(|| left.words.cmp(&right.words))
        });
        Ok(entries)
    }
}
