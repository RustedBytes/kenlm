use std::ops::Range;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::shared::{PROBING_VOCAB_ENTRY_SIZE, read_u32};
use crate::model::binary::trie_score::sorted_vocab_lookup;
use crate::model::binary::types::Buckets;
use crate::model::entry::FastHashMap;
use crate::model::io_util::murmur_hash64a;

pub(crate) const UNK: &str = "<unk>";

/// The words of a [`Model`](crate::Model) and their ids.
#[derive(Clone, Debug)]
pub struct Vocabulary {
    words: Words,
}

#[derive(Clone, Debug)]
enum Words {
    Map(FastHashMap<String, u32>),
    /// Hashed words inside a KenLM binary file. This also works for files
    /// that were written without vocabulary strings.
    Binary {
        bytes: ModelBytes,
        range: Range<usize>,
        kind: BinaryVocabulary,
        len: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum BinaryVocabulary {
    Probing(Buckets),
    Sorted,
}

impl Vocabulary {
    /// Whether the model knows the word.
    pub fn contains(&self, word: &str) -> bool {
        self.index(word).is_some()
    }

    /// The id of a word, or `None` if the model does not know it.
    ///
    /// `<unk>` has the id 0. Other ids depend on the file format.
    pub fn index(&self, word: &str) -> Option<u32> {
        match &self.words {
            Words::Map(indices) => indices.get(word).copied(),
            Words::Binary { .. } if word == UNK => Some(0),
            Words::Binary {
                bytes, range, kind, ..
            } => {
                let table = bytes.get(range.clone())?;
                let index = match kind {
                    BinaryVocabulary::Probing(buckets) => {
                        let key = murmur_hash64a(word.as_bytes(), 0);
                        let entry = buckets.find::<PROBING_VOCAB_ENTRY_SIZE>(table, key)?;
                        read_u32(entry, 8)
                    }
                    BinaryVocabulary::Sorted => sorted_vocab_lookup(table, word).ok(),
                };
                index.filter(|index| *index != 0)
            }
        }
    }

    /// The word before the first word of a sentence, `<s>`.
    pub fn begin_sentence(&self) -> &'static str {
        "<s>"
    }

    /// The word after the last word of a sentence, `</s>`.
    pub fn end_sentence(&self) -> &'static str {
        "</s>"
    }

    /// The word that stands for all unknown words, `<unk>`.
    pub fn not_found(&self) -> &'static str {
        UNK
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn len(&self) -> usize {
        match &self.words {
            Words::Map(indices) => indices.len(),
            Words::Binary { len, .. } => *len,
        }
    }

    /// Words by index. Binary files hold hashes only, so this is empty there.
    pub(crate) fn sorted_indices(&self) -> Vec<(&String, u32)> {
        let Words::Map(indices) = &self.words else {
            return Vec::new();
        };
        let mut entries = indices
            .iter()
            .map(|(word, index)| (word, *index))
            .collect::<Vec<_>>();
        entries.sort_by_key(|(_, index)| *index);
        entries
    }

    pub(crate) fn from_binary(
        bytes: ModelBytes,
        range: Range<usize>,
        kind: BinaryVocabulary,
        len: usize,
    ) -> Self {
        Self {
            words: Words::Binary {
                bytes,
                range,
                kind,
                len,
            },
        }
    }

    pub(crate) fn from_ids(ids: FastHashMap<String, u32>) -> Self {
        Self {
            words: Words::Map(ids),
        }
    }
}
