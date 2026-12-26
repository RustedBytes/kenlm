use std::ops::Range;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::probing_read::probing_vocab_lookup;
use crate::model::binary::trie_score::sorted_vocab_lookup;
use crate::model::entry::FastHashMap;

const UNK: &str = "<unk>";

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
    Probing,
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
                    BinaryVocabulary::Probing => probing_vocab_lookup(table, word),
                    BinaryVocabulary::Sorted => sorted_vocab_lookup(table, word),
                };
                index.ok().filter(|index| *index != 0)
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

    pub(crate) fn from_index_entries(entries: Vec<(u32, String)>) -> Self {
        Self {
            words: Words::Map(
                entries
                    .into_iter()
                    .map(|(index, word)| (word, index))
                    .collect(),
            ),
        }
    }

    pub(crate) fn from_unigrams(unigrams: Vec<String>) -> Self {
        let mut indices = FastHashMap::default();
        if unigrams.iter().any(|word| word == UNK) {
            indices.insert(UNK.to_owned(), 0);
        }
        let mut next = 1_u32;
        for word in unigrams {
            if indices.contains_key(&word) {
                continue;
            }
            indices.insert(word, next);
            next += 1;
        }
        Self {
            words: Words::Map(indices),
        }
    }
}
