use std::ops::Range;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::layout::advance;
use crate::model::error::{KenlmError, Result};

/// Data structure of a KenLM binary file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelType {
    /// Hash tables: the fastest.
    Probing,
    /// Hash tables with rest costs.
    RestProbing,
    /// Bit-packed trie: smaller but slower.
    Trie,
    /// Trie with compressed pointers.
    ArrayTrie,
    /// Trie with quantized scores.
    QuantTrie,
    /// Trie with quantized scores and compressed pointers: the smallest.
    QuantArrayTrie,
}

impl TryFrom<u32> for ModelType {
    type Error = KenlmError;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Probing),
            1 => Ok(Self::RestProbing),
            2 => Ok(Self::Trie),
            3 => Ok(Self::QuantTrie),
            4 => Ok(Self::ArrayTrie),
            5 => Ok(Self::QuantArrayTrie),
            other => Err(KenlmError::UnknownModelType(other)),
        }
    }
}

pub(crate) fn model_type_binary_id(model_type: ModelType) -> u32 {
    match model_type {
        ModelType::Probing => 0,
        ModelType::RestProbing => 1,
        ModelType::Trie => 2,
        ModelType::QuantTrie => 3,
        ModelType::ArrayTrie => 4,
        ModelType::QuantArrayTrie => 5,
    }
}

/// Header of a KenLM binary file.
#[derive(Clone, Debug, PartialEq)]
pub struct BinaryMetadata {
    /// Length of the longest n-grams.
    pub order: usize,
    /// Data structure of the file.
    pub model_type: ModelType,
    /// Whether the file ends with the vocabulary strings.
    pub has_vocabulary: bool,
    /// Version of the data structure.
    pub search_version: u32,
    /// Number of n-grams of every order, starting with unigrams.
    pub counts: Vec<u64>,
    /// Size of the hash tables relative to their contents.
    pub probing_multiplier: f32,
    /// Bits of quantized probabilities and backoffs.
    pub quant_bits: Option<(usize, usize)>,
    /// Maximum number of bits cut from pointers.
    pub array_bits: Option<usize>,
}

/// Positions of the tables in a probing file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProbingBinaryLayout {
    /// Offset of the header in the file.
    pub header_offset: usize,
    /// Offset of the hashed vocabulary in the file.
    pub vocab_offset: usize,
    /// Size of the hashed vocabulary in bytes.
    pub vocab_size: usize,
    /// Offset of the n-gram tables in the file.
    pub search_offset: usize,
    /// Size of all n-gram tables in bytes.
    pub search_size: usize,
    /// Offset of the vocabulary strings, which end the file if present.
    pub vocab_string_offset: usize,
    /// Offset of the unigrams in the file.
    pub unigram_offset: usize,
    /// Size of the unigrams in bytes.
    pub unigram_size: usize,
    /// Offset and size of the tables from bigrams up to one below the highest
    /// order.
    pub middle_table_offsets: Vec<(usize, usize)>,
    /// Offset and size of the table of the highest order, except for unigram
    /// models.
    pub longest_table_offset: Option<(usize, usize)>,
}

/// Positions of the tables in a trie file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrieBinaryLayout {
    /// Offset of the header in the file.
    pub header_offset: usize,
    /// Offset of the hashed vocabulary in the file.
    pub vocab_offset: usize,
    /// Size of the hashed vocabulary in bytes.
    pub vocab_size: usize,
    /// Offset of the n-gram tables in the file.
    pub search_offset: usize,
    /// Size of all n-gram tables in bytes.
    pub search_size: usize,
    /// Offset of the vocabulary strings, which end the file if present.
    pub vocab_string_offset: usize,
    /// Offset of the quantization tables, if any.
    pub quant_offset: Option<usize>,
    /// Size of the quantization tables in bytes.
    pub quant_size: usize,
    /// Offset of the unigrams in the file.
    pub unigram_offset: usize,
    /// Size of the unigrams in bytes.
    pub unigram_size: usize,
    /// Offset and size of the tables from bigrams up to one below the highest
    /// order.
    pub middle_offsets: Vec<(usize, usize)>,
    /// Offset and size of the pointer arrays in the same tables, if any.
    pub middle_bhiksha_offsets: Vec<Option<(usize, usize)>>,
    /// Offset and size of the table of the highest order, if any.
    pub longest_offset: Option<(usize, usize)>,
}

/// Header of a probing vocabulary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbingVocabHeader {
    /// Version of the vocabulary format.
    pub version: u32,
    /// Number of words, which is one more than the highest id.
    pub bound: u32,
}

/// Bucket of a probing vocabulary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbingVocabEntry {
    /// Hash of the word, 0 in empty buckets.
    pub key: u64,
    /// Id of the word.
    pub value: u32,
}

/// Scores of an n-gram.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbingProbBackoff {
    /// Log10 probability.
    pub prob: f32,
    /// Log10 backoff weight.
    pub backoff: f32,
}

/// Bucket of a table between unigrams and the highest order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbingMiddleEntry {
    /// Key of the n-gram, 0 in empty buckets.
    pub key: u64,
    /// Scores of the n-gram.
    pub value: ProbingProbBackoff,
}

/// Bucket of the table of the highest order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbingLongestEntry {
    /// Key of the n-gram, 0 in empty buckets.
    pub key: u64,
    /// Log10 probability.
    pub prob: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct ProbingBinary {
    pub(crate) bytes: ModelBytes,
    pub(crate) unigrams: Range<usize>,
    pub(crate) middle: Vec<HashedTable>,
    pub(crate) longest: Option<HashedTable>,
    /// Whether all orders but the longest have rest costs.
    pub(crate) rest: bool,
}

/// A hash table with linear probing inside a model file.
#[derive(Clone, Debug)]
pub(crate) struct HashedTable {
    pub(crate) range: Range<usize>,
    pub(crate) buckets: Buckets,
}

impl HashedTable {
    pub(crate) fn new((offset, size): (usize, usize), entry_size: usize) -> Result<Self> {
        Ok(Self {
            range: offset..advance(offset, size)?,
            buckets: Buckets::new(size, entry_size)?,
        })
    }
}

/// Maps keys to buckets like `key % count`, without a slow division.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buckets {
    count: u64,
    /// `2^64 / count`, rounded down.
    inverse: u64,
}

impl Buckets {
    pub(crate) fn new(table_size: usize, entry_size: usize) -> Result<Self> {
        let count = (table_size / entry_size) as u64;
        if count == 0 || !table_size.is_multiple_of(entry_size) {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        Ok(Self {
            count,
            inverse: u64::MAX / count,
        })
    }

    fn index(self, key: u64) -> usize {
        // At most two less than the exact quotient.
        let quotient = ((u128::from(key) * u128::from(self.inverse)) >> 64) as u64;
        let mut index = key - quotient * self.count;
        while index >= self.count {
            index -= self.count;
        }
        index as usize
    }

    /// Finds the entry of a key, which its first 8 bytes hold.
    pub(crate) fn find<const SIZE: usize>(self, table: &[u8], key: u64) -> Option<&[u8; SIZE]> {
        match self.find_slot::<SIZE>(table, key)? {
            (offset, true) => table.get(offset..)?.first_chunk(),
            (_, false) => None,
        }
    }

    /// Returns the offset of the entry of a key, or that of the free slot where
    /// it belongs, and whether the entry exists. The key 0 marks free slots, so
    /// it has none.
    pub(crate) fn find_slot<const SIZE: usize>(
        self,
        table: &[u8],
        key: u64,
    ) -> Option<(usize, bool)> {
        if key == 0 {
            return None;
        }
        let (entries, _) = table.as_chunks::<SIZE>();
        let mut bucket = self.index(key);
        for _ in 0..self.count {
            let found = u64::from_le_bytes(*entries.get(bucket)?.first_chunk()?);
            if found == key || found == 0 {
                return Some((bucket * SIZE, found == key));
            }
            bucket += 1;
            if bucket == entries.len() {
                bucket = 0;
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TrieBinary {
    pub(crate) bytes: ModelBytes,
    /// Offset of the unigrams.
    pub(crate) unigrams: usize,
    /// The highest word id.
    pub(crate) max_word: u32,
    pub(crate) middle: Vec<TrieTable>,
    pub(crate) longest: Option<TrieTable>,
    /// Offset of the vocabulary strings, if the file has them.
    pub(crate) strings: Option<usize>,
}

/// The records of one order in a trie. Each has a word, its values and, except
/// in the longest order, the index of its first child.
#[derive(Clone, Debug)]
pub(crate) struct TrieTable {
    /// High bits of the child indexes in array-compressed tries.
    pub(crate) pointers: Option<Range<usize>>,
    pub(crate) records: Range<usize>,
    pub(crate) word_bits: usize,
    pub(crate) values: TrieValues,
    pub(crate) next_bits: usize,
    pub(crate) record_bits: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum TrieValues {
    /// 31 bits of the probability and, except in the longest order, the backoff.
    Plain,
    /// Indexes into tables at these offsets.
    Quantized {
        prob_bits: usize,
        probs: usize,
        backoff_bits: usize,
        backoffs: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TrieQuantConfig {
    pub(crate) prob_bits: u8,
    pub(crate) backoff_bits: u8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TrieNodeRange {
    pub(crate) begin: u64,
    pub(crate) end: u64,
}

#[cfg(test)]
mod tests {
    use super::Buckets;

    #[test]
    fn buckets_match_the_remainder() {
        for count in [1, 2, 3, 7, 176_594, 1 << 20, 3_184_249, 4_294_967_311_usize] {
            let buckets = Buckets::new(count, 1).unwrap();
            let count = count as u64;
            let mut key = 1_u64;
            for step in 0..2000 {
                key = key.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(step);
                for key in [
                    key,
                    u64::MAX - step,
                    step,
                    key - key % count,
                    u64::MAX / count * count,
                ] {
                    assert_eq!(buckets.index(key) as u64, key % count, "{key} % {count}");
                }
            }
        }
        assert!(Buckets::new(0, 12).is_err());
        assert!(Buckets::new(13, 12).is_err());
    }
}
