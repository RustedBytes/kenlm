use crate::model::binary::bytes::ModelBytes;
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
    pub(crate) layout: ProbingBinaryLayout,
    pub(crate) rest: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct TrieBinary {
    pub(crate) bytes: ModelBytes,
    pub(crate) layout: TrieBinaryLayout,
    pub(crate) counts: Vec<u64>,
    pub(crate) quant: Option<TrieQuantConfig>,
    pub(crate) array_bits: Option<u8>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TrieQuantConfig {
    pub(crate) prob_bits: u8,
    pub(crate) backoff_bits: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ProbingScoredEntry {
    pub(crate) key: u64,
    pub(crate) value: ProbingWeights,
    pub(crate) independent_left: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ProbingWeights {
    pub(crate) prob: f32,
    pub(crate) backoff: f32,
    pub(crate) rest: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TrieNodeRange {
    pub(crate) begin: u64,
    pub(crate) end: u64,
}
