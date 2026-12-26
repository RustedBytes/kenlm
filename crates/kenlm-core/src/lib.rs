//! Loads, scores and writes n-gram language models.
//!
#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

mod model;
mod text;

pub use model::{
    ArpaLoadComplain, BinaryFormat, Config, FullScore, KenlmError, LoadMethod, Model, NGramEntry,
    Result, Scorer, State, Vocabulary, convert_model, write_arpa_entries,
};
pub use text::{is_token_separator, split_tokens};

/// Parts of the KenLM binary formats, for tools that inspect model files.
///
/// Loading and scoring do not need this module: see [`Model`].
pub mod format {
    pub use crate::model::{
        BinaryMetadata, ModelType, ProbingBinaryLayout, ProbingLongestEntry, ProbingMiddleEntry,
        ProbingProbBackoff, ProbingVocabEntry, ProbingVocabHeader, TrieBinaryLayout, bitpack_get,
        bitpack_set, decode_stored_prob_bits, is_rust_binary, murmur_hash64a,
        probing_binary_layout, probing_combine_word_hash, probing_independent_left,
        probing_longest_table_lookup, probing_middle_table_lookup, probing_unigram,
        probing_vocab_bucket_count, probing_vocab_header, probing_vocab_lookup,
        probing_vocab_lookup_bytes, probing_vocab_lookup_hash, probing_vocab_table_entry,
        probing_vocab_table_lookup, read_binary_metadata, recognize_binary, recognize_binary_type,
        trie_binary_layout,
    };
}
