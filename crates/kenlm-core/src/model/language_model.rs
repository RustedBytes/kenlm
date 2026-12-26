use crate::model::binary::types::{ProbingBinary, TrieBinary};
use crate::model::entry::{Entry, EntryIdMap, FastHashMap, NGramEntry};
use crate::model::vocabulary::Vocabulary;

/// An n-gram language model.
///
/// Load one with [`Model::load`]. A model never changes, so threads can share
/// it by reference or in an [`Arc`](std::sync::Arc).
///
/// Models from ARPA files hold all n-grams and can be written to any format.
/// Models from KenLM binary files hold only hashes: they are fast to load and
/// need less memory, but cannot be converted.
#[derive(Clone, Debug)]
pub struct Model {
    pub(crate) order: usize,
    pub(crate) entries: FastHashMap<Vec<String>, Entry>,
    pub(crate) entry_ids_by_order: Vec<EntryIdMap>,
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
    /// The result is empty for models that were loaded from KenLM binary files.
    pub fn ngrams(&self) -> Vec<NGramEntry> {
        let mut entries = self
            .entries
            .iter()
            .map(|(words, entry)| NGramEntry {
                words: words.clone(),
                log_prob: entry.prob,
                backoff: entry.backoff,
            })
            .collect::<Vec<_>>();
        entries.sort_by(|left, right| {
            left.words
                .len()
                .cmp(&right.words.len())
                .then_with(|| left.words.cmp(&right.words))
        });
        entries
    }
}
