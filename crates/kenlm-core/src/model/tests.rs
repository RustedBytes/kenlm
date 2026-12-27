use std::fs;
use std::io::{BufReader, Cursor};
use std::path::Path;

use crate::model::arpa_stream::ArpaStream;
use crate::model::binary::layout::{probing_search_layout, sorted_vocab_size, trie_search_layout};
use crate::model::binary::metadata::{
    is_rust_binary, probing_binary_layout, read_binary_metadata, recognize_binary,
    trie_binary_layout,
};
use crate::model::binary::probing_read::{
    decode_stored_prob_bits, probing_combine_word_hash, probing_independent_left,
    probing_longest_table_lookup, probing_middle_table_lookup, probing_unigram,
    probing_vocab_bucket_count, probing_vocab_header, probing_vocab_lookup,
    probing_vocab_lookup_bytes, probing_vocab_table_entry, probing_vocab_table_lookup,
};
use crate::model::binary::probing_write::{probing_key, stream_probing_binary};
use crate::model::binary::shared::{
    BINARY_MAGIC_BYTES, BINARY_SANITY_MAGIC_SIZE, BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE,
    PROBING_LONGEST_ENTRY_SIZE, PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE,
    PROBING_REST_WEIGHTS_SIZE, PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE,
    QUANT_TRIE_VERSION, REST_PROBING_MIDDLE_ENTRY_SIZE, RUST_BINARY_MAGIC_V1, align8,
    probing_vocab_size,
};
use crate::model::binary::types::{
    BinaryMetadata, ModelType, ProbingProbBackoff, ProbingVocabEntry, ProbingVocabHeader,
};
use crate::model::config::{Config, LoadMethod};
use crate::model::convert::{BinaryFormat, convert_model};
use crate::model::entry::NGramEntry;
use crate::model::error::KenlmError;
use crate::model::io_util::{bitpack_get, bitpack_set, murmur_hash64a};
use crate::model::language_model::Model;

fn rust_binary_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "kenlm-rust-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ))
}

fn rust_binary_bytes(order: u32, entries: &[(&[&str], f32, Option<f32>)]) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(RUST_BINARY_MAGIC_V1);
    bytes.extend_from_slice(&order.to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let mut unigrams = entries
        .iter()
        .filter_map(|(words, _, _)| {
            if words.len() == 1 {
                Some(words[0])
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    unigrams.sort();
    unigrams.dedup();
    bytes.extend_from_slice(&(unigrams.len() as u64).to_le_bytes());
    let mut next = 1_u32;
    for word in unigrams {
        let index = if word == "<unk>" {
            0
        } else {
            let index = next;
            next += 1;
            index
        };
        bytes.extend_from_slice(&index.to_le_bytes());
        bytes.extend_from_slice(&(word.len() as u32).to_le_bytes());
        bytes.extend_from_slice(word.as_bytes());
    }
    for (words, prob, backoff) in entries {
        bytes.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for word in *words {
            bytes.extend_from_slice(&(word.len() as u32).to_le_bytes());
            bytes.extend_from_slice(word.as_bytes());
        }
        bytes.extend_from_slice(&prob.to_le_bytes());
        match backoff {
            Some(backoff) => {
                bytes.push(1);
                bytes.extend_from_slice(&backoff.to_le_bytes());
            }
            None => bytes.push(0),
        }
    }
    bytes
}

fn assert_invalid_rust_binary(bytes: Vec<u8>) {
    let path = rust_binary_path("invalid-cache");
    std::fs::write(&path, bytes).unwrap();
    let err = Model::load_rust_binary(&path).unwrap_err();
    assert!(matches!(err, KenlmError::InvalidRustBinary), "{err}");
    let _ = std::fs::remove_file(path);
}

fn write_probing_vocab_entry(table: &mut [u8], bucket: usize, key: u64, value: u32) {
    let offset = bucket * PROBING_VOCAB_ENTRY_SIZE;
    table[offset..offset + 8].copy_from_slice(&key.to_le_bytes());
    table[offset + 8..offset + 12].copy_from_slice(&value.to_le_bytes());
}

fn write_probing_middle_entry(table: &mut [u8], bucket: usize, key: u64, prob: f32, backoff: f32) {
    let offset = bucket * PROBING_MIDDLE_ENTRY_SIZE;
    table[offset..offset + 8].copy_from_slice(&key.to_le_bytes());
    table[offset + 8..offset + 12].copy_from_slice(&(prob.to_bits() & 0x7fff_ffff).to_le_bytes());
    table[offset + 12..offset + 16].copy_from_slice(&backoff.to_le_bytes());
}

fn write_probing_longest_entry(table: &mut [u8], bucket: usize, key: u64, prob: f32) {
    let offset = bucket * PROBING_LONGEST_ENTRY_SIZE;
    table[offset..offset + 8].copy_from_slice(&key.to_le_bytes());
    table[offset + 8..offset + 12].copy_from_slice(&(prob.to_bits() & 0x7fff_ffff).to_le_bytes());
}

fn insert_probing_vocab_word(vocab: &mut [u8], word: &str, value: u32) {
    let key = murmur_hash64a(word.as_bytes(), 0);
    let table = &mut vocab[PROBING_VOCAB_HEADER_SIZE..];
    let buckets = table.len() / PROBING_VOCAB_ENTRY_SIZE;
    let mut bucket = (key % buckets as u64) as usize;
    loop {
        let offset = bucket * PROBING_VOCAB_ENTRY_SIZE;
        if u64::from_le_bytes(table[offset..offset + 8].try_into().unwrap()) == 0 {
            write_probing_vocab_entry(table, bucket, key, value);
            return;
        }
        bucket = (bucket + 1) % buckets;
    }
}

fn synthetic_probing_vocab(words: &[(&str, u32)], buckets: usize) -> Vec<u8> {
    let mut vocab = vec![0_u8; PROBING_VOCAB_HEADER_SIZE + buckets * PROBING_VOCAB_ENTRY_SIZE];
    let bound = words.iter().map(|(_, value)| *value).max().unwrap_or(0) + 1;
    vocab[..4].copy_from_slice(&0_u32.to_le_bytes());
    vocab[4..8].copy_from_slice(&bound.to_le_bytes());
    for (word, value) in words {
        insert_probing_vocab_word(&mut vocab, word, *value);
    }
    vocab
}

#[test]
fn loads_fixture_arpa() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    assert_eq!(model.order(), 5);
    assert!(model.vocabulary().contains("looking"));
    assert!(model.vocabulary().contains("<unk>"));
    assert_eq!(model.vocabulary().index("<unk>"), Some(0));
    assert_eq!(model.vocabulary().index(","), Some(1));
    assert_eq!(model.ngrams().unwrap().len(), 105);
}

#[test]
fn scores_known_sentence_with_long_ngram_matches() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let scores = model.full_scores("looking on a little more", true, true);
    assert_eq!(scores[0].ngram_length, 2);
    assert_eq!(scores[1].ngram_length, 3);
    assert_eq!(scores[2].ngram_length, 4);
    assert_eq!(scores[3].ngram_length, 5);
    assert_eq!(scores[4].ngram_length, 5);
    assert!((scores[4].log_prob - -0.001813953).abs() < 0.000001);
}

#[test]
fn maps_oov_to_unk_when_available() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let scores = model.full_scores("notinvocab however", false, false);
    assert!(scores[0].oov);
    assert_eq!(scores[0].ngram_length, 1);
    assert_eq!(scores[1].ngram_length, 2);
}

#[test]
fn supports_models_without_unk() {
    let model = Model::load("../../lm/test_nounk.arpa").unwrap();
    let scores = model.full_scores("notinvocab however", false, false);
    assert!(scores[0].oov);
    assert_eq!(scores[0].ngram_length, 1);
    assert!((scores[0].log_prob - -100.0).abs() < 0.000001);
}

#[test]
fn recognizes_kenlm_binary_magic_prefix() {
    let path = std::env::temp_dir().join(format!("kenlm-rust-binary-magic-{}", std::process::id()));
    std::fs::write(
        &path,
        b"mmap lm http://kheafield.com/code format version 5\n\0extra",
    )
    .unwrap();
    assert!(recognize_binary(&path).unwrap());
    let _ = std::fs::remove_file(path);
}

#[test]
fn reads_kenlm_binary_metadata_header() {
    let path =
        std::env::temp_dir().join(format!("kenlm-rust-binary-header-{}", std::process::id()));
    let mut bytes = vec![0_u8; BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = 3;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&2_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = 1;
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20].copy_from_slice(&7_u32.to_le_bytes());
    bytes.extend_from_slice(&10_u64.to_le_bytes());
    bytes.extend_from_slice(&20_u64.to_le_bytes());
    bytes.extend_from_slice(&30_u64.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.order, 3);
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert!(metadata.has_vocabulary);
    assert_eq!(metadata.search_version, 7);
    assert_eq!(metadata.counts, vec![10, 20, 30]);
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_cpp_compatible_kenlm_sanity_header() {
    let path = rust_binary_path("cpp-compatible-sanity.binary");
    let model = Model::load("../../lm/test.arpa").unwrap();
    model.write_kenlm_trie_binary(&path).unwrap();

    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(
        &bytes[..BINARY_MAGIC_BYTES.len()],
        BINARY_MAGIC_BYTES,
        "KenLM mmap magic should be written first"
    );

    let sanity = &bytes[BINARY_SANITY_MAGIC_SIZE..BINARY_SANITY_SIZE];
    assert_eq!(f32::from_le_bytes(sanity[0..4].try_into().unwrap()), 0.0);
    assert_eq!(f32::from_le_bytes(sanity[4..8].try_into().unwrap()), 1.0);
    assert_eq!(f32::from_le_bytes(sanity[8..12].try_into().unwrap()), -0.5);
    assert_eq!(u32::from_le_bytes(sanity[12..16].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(sanity[16..20].try_into().unwrap()),
        u32::MAX
    );
    assert_eq!(u32::from_le_bytes(sanity[20..24].try_into().unwrap()), 0);
    assert_eq!(u64::from_le_bytes(sanity[24..32].try_into().unwrap()), 1);

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert_eq!(metadata.search_version, 1);

    let _ = std::fs::remove_file(path);
}

#[test]
fn computes_probing_binary_layout() {
    let path =
        std::env::temp_dir().join(format!("kenlm-rust-probing-layout-{}", std::process::id()));
    let order = 3_usize;
    let counts = [10_u64, 20, 30];
    let mut bytes =
        vec![0_u8; align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order)];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order as u8;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&0_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = 1;
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20].copy_from_slice(&0_u32.to_le_bytes());
    let mut count_offset = BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE;
    for count in counts {
        bytes[count_offset..count_offset + 8].copy_from_slice(&count.to_le_bytes());
        count_offset += 8;
    }
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let vocab_size = probing_vocab_size(10, 1.5).unwrap();
    let (search_size, _, _, _) = probing_search_layout(
        &BinaryMetadata {
            order,
            model_type: ModelType::Probing,
            has_vocabulary: true,
            search_version: 0,
            counts: counts.to_vec(),
            probing_multiplier: 1.5,
            quant_bits: None,
            array_bits: None,
        },
        header_size + vocab_size,
    )
    .unwrap();
    bytes.resize(header_size + vocab_size + search_size, 0);
    std::fs::write(&path, bytes).unwrap();

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.vocab_offset, header_size);
    assert_eq!(layout.vocab_size, vocab_size);
    assert_eq!(layout.search_offset, header_size + vocab_size);
    assert_eq!(layout.unigram_size, 88);
    assert_eq!(layout.middle_table_offsets.len(), 1);
    assert_eq!(layout.longest_table_offset.unwrap().1, 540);
    let _ = std::fs::remove_file(path);
}

#[test]
fn computes_rest_probing_binary_layout() {
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-probing-layout-{}",
        std::process::id()
    ));
    let order = 3_usize;
    let counts = [10_u64, 20, 30];
    let mut bytes =
        vec![0_u8; align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order)];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order as u8;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&1_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = 1;
    let mut count_offset = BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE;
    for count in counts {
        bytes[count_offset..count_offset + 8].copy_from_slice(&count.to_le_bytes());
        count_offset += 8;
    }
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let vocab_size = probing_vocab_size(10, 1.5).unwrap();
    let (search_size, _, _, _) = probing_search_layout(
        &BinaryMetadata {
            order,
            model_type: ModelType::RestProbing,
            has_vocabulary: true,
            search_version: 0,
            counts: counts.to_vec(),
            probing_multiplier: 1.5,
            quant_bits: None,
            array_bits: None,
        },
        header_size + vocab_size,
    )
    .unwrap();
    bytes.resize(header_size + vocab_size + search_size, 0);
    std::fs::write(&path, bytes).unwrap();

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.unigram_size, 132);
    assert_eq!(layout.middle_table_offsets.len(), 1);
    assert_eq!(layout.middle_table_offsets[0].1, 600);
    assert_eq!(layout.longest_table_offset.unwrap().1, 540);
    let _ = std::fs::remove_file(path);
}

#[test]
fn computes_plain_trie_binary_layout() {
    let path = std::env::temp_dir().join(format!("kenlm-rust-trie-layout-{}", std::process::id()));
    let order = 3_usize;
    let counts = [10_u64, 20, 30];
    let mut bytes =
        vec![0_u8; align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order)];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order as u8;
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&2_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = 1;
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20].copy_from_slice(&1_u32.to_le_bytes());
    let mut count_offset = BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE;
    for count in counts {
        bytes[count_offset..count_offset + 8].copy_from_slice(&count.to_le_bytes());
        count_offset += 8;
    }

    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let vocab_size = sorted_vocab_size(10).unwrap();
    let (search_size, _, _, _) = trie_search_layout(
        &BinaryMetadata {
            order,
            model_type: ModelType::Trie,
            has_vocabulary: true,
            search_version: 1,
            counts: counts.to_vec(),
            probing_multiplier: 0.0,
            quant_bits: None,
            array_bits: None,
        },
        header_size + vocab_size,
    )
    .unwrap();
    bytes.resize(header_size + vocab_size + search_size, 0);
    std::fs::write(&path, bytes).unwrap();

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.vocab_offset, header_size);
    assert_eq!(layout.vocab_size, vocab_size);
    assert_eq!(layout.search_offset, header_size + vocab_size);
    assert_eq!(layout.unigram_size, 192);
    assert_eq!(layout.middle_offsets.len(), 1);
    assert_eq!(layout.middle_offsets[0].1, 197);
    assert_eq!(layout.longest_offset.unwrap().1, 144);
    assert_eq!(
        layout.vocab_string_offset,
        layout.search_offset + layout.search_size
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn computes_quant_trie_binary_layout() {
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-quant-trie-layout-{}",
        std::process::id()
    ));
    let order = 3_usize;
    let counts = [10_u64, 20, 30];
    let mut bytes =
        vec![0_u8; align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order)];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order as u8;
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&3_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = 1;
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20].copy_from_slice(&1_u32.to_le_bytes());
    let mut count_offset = BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE;
    for count in counts {
        bytes[count_offset..count_offset + 8].copy_from_slice(&count.to_le_bytes());
        count_offset += 8;
    }

    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let vocab_size = sorted_vocab_size(10).unwrap();
    let quant_offset = header_size + vocab_size;
    bytes.resize(quant_offset + 8, 0);
    bytes[quant_offset] = QUANT_TRIE_VERSION;
    bytes[quant_offset + 1] = 8;
    bytes[quant_offset + 2] = 7;
    let metadata = BinaryMetadata {
        order,
        model_type: ModelType::QuantTrie,
        has_vocabulary: true,
        search_version: 1,
        counts: counts.to_vec(),
        probing_multiplier: 0.0,
        quant_bits: Some((8, 7)),
        array_bits: None,
    };
    let (search_size, _, _, _) = trie_search_layout(&metadata, header_size + vocab_size).unwrap();
    bytes.resize(header_size + vocab_size + search_size, 0);
    std::fs::write(&path, bytes).unwrap();

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::QuantTrie);
    assert_eq!(metadata.quant_bits, Some((8, 7)));

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.quant_offset, Some(quant_offset));
    assert_eq!(layout.quant_size, 8 + (256 + 128) * 4 + 256 * 4);
    assert_eq!(layout.unigram_offset, quant_offset + layout.quant_size);
    assert_eq!(layout.middle_offsets.len(), 1);
    assert_eq!(layout.middle_offsets[0].1, 71);
    assert_eq!(layout.longest_offset.unwrap().1, 55);
    let _ = std::fs::remove_file(path);
}

#[test]
fn probing_vocab_table_lookup_uses_linear_probing() {
    let mut table = vec![0_u8; 5 * PROBING_VOCAB_ENTRY_SIZE];
    write_probing_vocab_entry(&mut table, 3, 3, 17);
    write_probing_vocab_entry(&mut table, 4, 8, 29);

    assert_eq!(
        probing_vocab_table_entry(&table, 4).unwrap(),
        ProbingVocabEntry { key: 8, value: 29 }
    );
    assert_eq!(probing_vocab_table_lookup(&table, 3).unwrap(), Some(17));
    assert_eq!(probing_vocab_table_lookup(&table, 8).unwrap(), Some(29));
    assert_eq!(probing_vocab_table_lookup(&table, 13).unwrap(), None);
}

#[test]
fn probing_vocab_lookup_reads_synthetic_vocab_bytes() {
    let vocab = synthetic_probing_vocab(&[("alpha", 1), ("bravo", 2), ("charlie", 3)], 7);

    assert_eq!(
        probing_vocab_header(&vocab).unwrap(),
        ProbingVocabHeader {
            version: 0,
            bound: 4,
        }
    );
    assert_eq!(probing_vocab_bucket_count(&vocab).unwrap(), 7);
    assert_eq!(probing_vocab_lookup(&vocab, "alpha").unwrap(), 1);
    assert_eq!(probing_vocab_lookup_bytes(&vocab, b"alpha").unwrap(), 1);
    assert_eq!(probing_vocab_lookup(&vocab, "bravo").unwrap(), 2);
    assert_eq!(probing_vocab_lookup(&vocab, "charlie").unwrap(), 3);
    assert_eq!(probing_vocab_lookup(&vocab, "missing").unwrap(), 0);
    assert_eq!(probing_vocab_lookup(&vocab, "<unk>").unwrap(), 0);
}

#[test]
fn probing_vocab_table_rejects_misaligned_bytes() {
    let err = probing_vocab_table_lookup(&[0_u8; PROBING_VOCAB_ENTRY_SIZE + 1], 1).unwrap_err();
    assert!(matches!(err, KenlmError::InvalidBinaryHeader));
}

#[test]
fn probing_unigram_reads_prob_backoff_pairs_by_word_index() {
    let mut search = vec![0_u8; 3 * PROBING_PROB_BACKOFF_SIZE];
    search[PROBING_PROB_BACKOFF_SIZE..PROBING_PROB_BACKOFF_SIZE + 4]
        .copy_from_slice(&(-2.25_f32).to_le_bytes());
    search[PROBING_PROB_BACKOFF_SIZE + 4..2 * PROBING_PROB_BACKOFF_SIZE]
        .copy_from_slice(&0.75_f32.to_le_bytes());

    assert_eq!(
        probing_unigram(&search, 1).unwrap(),
        ProbingProbBackoff {
            prob: -2.25,
            backoff: 0.75,
        }
    );
    assert!(matches!(
        probing_unigram(&search, 3).unwrap_err(),
        KenlmError::InvalidBinaryHeader
    ));
}

#[test]
fn probing_middle_and_longest_tables_use_linear_probing() {
    let mut middle = vec![0_u8; 5 * PROBING_MIDDLE_ENTRY_SIZE];
    write_probing_middle_entry(&mut middle, 3, 3, -1.5, 0.25);
    write_probing_middle_entry(&mut middle, 4, 8, -2.75, -0.5);

    assert_eq!(
        probing_middle_table_lookup(&middle, 3).unwrap(),
        Some(ProbingProbBackoff {
            prob: -1.5,
            backoff: 0.25,
        })
    );
    assert_eq!(
        probing_middle_table_lookup(&middle, 8).unwrap(),
        Some(ProbingProbBackoff {
            prob: -2.75,
            backoff: -0.5,
        })
    );
    assert_eq!(probing_middle_table_lookup(&middle, 13).unwrap(), None);
    assert_eq!(probing_middle_table_lookup(&middle, 0).unwrap(), None);

    let mut longest = vec![0_u8; 5 * PROBING_LONGEST_ENTRY_SIZE];
    write_probing_longest_entry(&mut longest, 3, 3, -3.5);
    write_probing_longest_entry(&mut longest, 4, 8, -4.75);

    assert_eq!(
        probing_longest_table_lookup(&longest, 3).unwrap(),
        Some(-3.5)
    );
    assert_eq!(
        probing_longest_table_lookup(&longest, 8).unwrap(),
        Some(-4.75)
    );
    assert_eq!(probing_longest_table_lookup(&longest, 13).unwrap(), None);
    assert_eq!(probing_longest_table_lookup(&longest, 0).unwrap(), None);
}

#[test]
fn probing_search_tables_reject_misaligned_bytes() {
    assert!(matches!(
        probing_middle_table_lookup(&[0_u8; PROBING_MIDDLE_ENTRY_SIZE + 1], 1).unwrap_err(),
        KenlmError::InvalidBinaryHeader
    ));
    assert!(matches!(
        probing_longest_table_lookup(&[0_u8; PROBING_LONGEST_ENTRY_SIZE + 1], 1).unwrap_err(),
        KenlmError::InvalidBinaryHeader
    ));
}

#[test]
fn probing_hash_and_stored_prob_helpers_match_expected_bit_layout() {
    let stored = (-6.5_f32).to_bits() & 0x7fff_ffff;
    assert!(!probing_independent_left(stored));
    assert!(probing_independent_left(stored | 0x8000_0000));
    assert_eq!(decode_stored_prob_bits(stored), -6.5);
    assert_eq!(
        probing_combine_word_hash(0x1234_5678_9abc_def0, 42),
        0x1234_5678_9abc_def0_u64.wrapping_mul(8_978_948_897_894_561_157)
            ^ 43_u64.wrapping_mul(17_894_857_484_156_487_943)
    );
}

#[test]
#[cfg(feature = "gzip")]
fn loads_gzip_arpa() {
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;

    let path = std::env::temp_dir().join(format!("kenlm-rust-arpa-{}.gz", std::process::id()));
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(std::fs::read("../../lm/test.arpa").unwrap().as_slice())
        .unwrap();
    std::fs::write(&path, encoder.finish().unwrap()).unwrap();
    let model = Model::load(&path).unwrap();
    assert_eq!(model.order(), 5);
    let _ = std::fs::remove_file(path);
}

#[test]
#[cfg(feature = "zstd")]
fn loads_zstd_arpa() {
    let path = std::env::temp_dir().join(format!("kenlm-rust-arpa-{}.zst", std::process::id()));
    let compressed = zstd::stream::encode_all(
        std::fs::read("../../lm/test.arpa").unwrap().as_slice(),
        zstd::DEFAULT_COMPRESSION_LEVEL,
    )
    .unwrap();
    std::fs::write(&path, compressed).unwrap();
    let model = Model::load(&path).unwrap();
    assert_eq!(model.order(), 5);
    let _ = std::fs::remove_file(path);
}

#[test]
#[cfg(not(feature = "gzip"))]
fn compressed_arpa_reports_disabled_feature() {
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-disabled-compression-{}.gz",
        std::process::id()
    ));
    std::fs::write(&path, std::fs::read("../../lm/test.arpa").unwrap()).unwrap();
    let err = Model::load(&path).unwrap_err();
    assert!(matches!(
        err,
        KenlmError::UnsupportedCompressedArpa { ref extension } if extension == "gz"
    ));
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_parseable_arpa() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let mut bytes = Vec::new();
    model.write_arpa(&mut bytes).unwrap();
    let round_trip = Model::from_arpa_reader(BufReader::new(bytes.as_slice())).unwrap();
    assert_eq!(round_trip.order(), model.order());
    assert_eq!(
        round_trip.ngrams().unwrap().len(),
        model.ngrams().unwrap().len()
    );
}

#[test]
fn rejects_arpa_count_mismatch() {
    let arpa = "\\data\\
ngram 1=2

\\1-grams:
-1 a

\\end\\
";
    let err = Model::from_arpa_reader(BufReader::new(arpa.as_bytes())).unwrap_err();
    assert!(err.to_string().contains("count mismatch"), "{err}");
}

#[test]
fn rejects_arpa_without_end_marker() {
    let arpa = "\\data\\
ngram 1=1

\\1-grams:
-1 a
";
    let err = Model::from_arpa_reader(BufReader::new(arpa.as_bytes())).unwrap_err();
    assert!(err.to_string().contains("missing \\end"), "{err}");
}

#[test]
fn writes_and_loads_rust_binary_cache() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!("kenlm-rust-cache-{}", std::process::id()));
    model.write_rust_binary(&path).unwrap();
    assert!(is_rust_binary(&path).unwrap());
    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    assert_eq!(
        loaded.ngrams().unwrap().len(),
        model.ngrams().unwrap().len()
    );
    assert_eq!(
        loaded.vocabulary().index("<unk>"),
        model.vocabulary().index("<unk>")
    );
    assert_eq!(
        loaded.vocabulary().index(","),
        model.vocabulary().index(",")
    );
    assert_eq!(
        loaded.vocabulary().index("looking"),
        model.vocabulary().index("looking")
    );
    assert_eq!(
        loaded.score_sentence("looking on a little more", true, true),
        model.score_sentence("looking on a little more", true, true)
    );
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_plain_kenlm_trie_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!("kenlm-rust-trie-cache-{}", std::process::id()));
    model.write_kenlm_trie_binary(&path).unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert_eq!(metadata.order, model.order());
    assert!(metadata.has_vocabulary);
    assert_eq!(metadata.search_version, 1);

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.middle_offsets.len(), model.order() - 2);
    assert!(layout.longest_offset.is_some());

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    assert_eq!(loaded.vocabulary().index("<unk>"), Some(0));
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let expected = model.score_sentence(sentence, true, true);
        let actual = loaded.score_sentence(sentence, true, true);
        assert!(
            (expected - actual).abs() < 0.0001,
            "{sentence:?}: ARPA score {expected} != written TRIE score {actual}"
        );
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_quant_kenlm_trie_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-quant-trie-cache-{}",
        std::process::id()
    ));
    model.write_kenlm_quant_trie_binary(&path, 8, 8).unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::QuantTrie);
    assert_eq!(metadata.quant_bits, Some((8, 8)));
    assert_eq!(metadata.order, model.order());

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.quant_offset, Some(layout.search_offset));
    assert!(layout.quant_size > 8);

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    for score in loaded.full_scores("looking on a little more", true, true) {
        assert!(score.log_prob.is_finite());
        assert!(score.ngram_length > 0);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_array_kenlm_trie_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-array-trie-cache-{}",
        std::process::id()
    ));
    model.write_kenlm_array_trie_binary(&path, 255).unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::ArrayTrie);
    assert_eq!(metadata.array_bits, Some(255));
    assert_eq!(metadata.order, model.order());

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.middle_bhiksha_offsets.len(), model.order() - 2);
    assert!(layout.middle_bhiksha_offsets.iter().all(Option::is_some));

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let expected = model.score_sentence(sentence, true, true);
        let actual = loaded.score_sentence(sentence, true, true);
        assert!(
            (expected - actual).abs() < 0.0001,
            "{sentence:?}: ARPA score {expected} != written ARRAY_TRIE score {actual}"
        );
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_quant_array_kenlm_trie_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-quant-array-trie-cache-{}",
        std::process::id()
    ));
    model
        .write_kenlm_quant_array_trie_binary(&path, 8, 8, 255)
        .unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::QuantArrayTrie);
    assert_eq!(metadata.quant_bits, Some((8, 8)));
    assert_eq!(metadata.array_bits, Some(255));
    assert_eq!(metadata.order, model.order());

    let layout = trie_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.quant_offset, Some(layout.search_offset));
    assert!(layout.middle_bhiksha_offsets.iter().all(Option::is_some));

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    for score in loaded.full_scores("looking on a little more", true, true) {
        assert!(score.log_prob.is_finite());
        assert!(score.ngram_length > 0);
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_probing_kenlm_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path =
        std::env::temp_dir().join(format!("kenlm-rust-probing-cache-{}", std::process::id()));
    model.write_kenlm_probing_binary(&path).unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::Probing);
    assert_eq!(metadata.search_version, 0);
    assert!(metadata.has_vocabulary);

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    assert_eq!(layout.middle_table_offsets.len(), model.order() - 2);
    assert!(layout.longest_table_offset.is_some());

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    assert_eq!(loaded.vocabulary().index("<unk>"), Some(0));
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let expected = model.score_sentence(sentence, true, true);
        let actual = loaded.score_sentence(sentence, true, true);
        assert!(
            (expected - actual).abs() < 0.0001,
            "{sentence:?}: ARPA score {expected} != written PROBING score {actual}"
        );
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writes_and_loads_rest_probing_kenlm_binary() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-probing-cache-{}",
        std::process::id()
    ));
    model.write_kenlm_rest_probing_binary(&path).unwrap();
    assert!(recognize_binary(&path).unwrap());

    let metadata = read_binary_metadata(&path).unwrap().unwrap();
    assert_eq!(metadata.model_type, ModelType::RestProbing);
    assert_eq!(metadata.search_version, 0);
    assert!(metadata.has_vocabulary);

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    assert_eq!(
        layout.unigram_size,
        (metadata.counts[0] as usize + 1) * PROBING_REST_WEIGHTS_SIZE
    );
    assert_eq!(layout.middle_table_offsets.len(), model.order() - 2);
    assert!(layout.longest_table_offset.is_some());

    let loaded = Model::load(&path).unwrap();
    assert_eq!(loaded.order(), model.order());
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let expected = model.score_sentence(sentence, true, true);
        let actual = loaded.score_sentence(sentence, true, true);
        assert!(
            (expected - actual).abs() < 0.0001,
            "{sentence:?}: ARPA score {expected} != written REST_PROBING score {actual}"
        );
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn rest_probing_lower_writer_uses_lower_order_rest_costs() {
    let high = Model::from_arpa_reader(BufReader::new(
        "\\data\\
ngram 1=4
ngram 2=2
ngram 3=1

\\1-grams:
-0.1 <unk> -0.01
-0.2 a -0.02
-0.3 b -0.03
-0.4 c -0.04

\\2-grams:
-0.5 a b -0.05
-0.6 b c -0.06

\\3-grams:
-0.7 a b c

\\end\\
"
        .as_bytes(),
    ))
    .unwrap();
    let lower_unigram = Model::from_arpa_reader(BufReader::new(
        "\\data\\
ngram 1=4

\\1-grams:
-1.0 <unk>
-1.1 a
-1.2 b
-1.3 c

\\end\\
"
        .as_bytes(),
    ))
    .unwrap();
    let lower_bigram = Model::from_arpa_reader(BufReader::new(
        "\\data\\
ngram 1=4
ngram 2=1

\\1-grams:
-0.9 <unk> -0.10
-0.8 a -0.20
-0.7 b -0.30
-0.6 c -0.40

\\2-grams:
-2.5 a b

\\end\\
"
        .as_bytes(),
    ))
    .unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-lower-probing-{}",
        std::process::id()
    ));

    high.write_kenlm_rest_probing_binary_with_lower(
        &path,
        &[lower_unigram.clone(), lower_bigram.clone()],
    )
    .unwrap();

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let a_id = high.vocabulary().index("a").unwrap() as usize;
    let a_offset = layout.unigram_offset + a_id * PROBING_REST_WEIGHTS_SIZE;
    let a_rest = f32::from_le_bytes(bytes[a_offset + 8..a_offset + 12].try_into().unwrap());
    assert!((a_rest - lower_unigram.score_ngram_words(&["a".to_owned()])).abs() < 0.000001);

    let key = probing_key(&["a", "b"].map(|word| high.vocabulary().index(word).unwrap()));
    let (middle_offset, middle_size) = layout.middle_table_offsets[0];
    let entry = bytes[middle_offset..middle_offset + middle_size]
        .as_chunks::<REST_PROBING_MIDDLE_ENTRY_SIZE>()
        .0
        .iter()
        .find(|entry| entry[..8] == key.to_le_bytes())
        .unwrap();
    let weight = |offset: usize| f32::from_le_bytes(entry[offset..offset + 4].try_into().unwrap());
    let rest = lower_bigram.score_ngram_words(&["a".to_owned(), "b".to_owned()]);
    assert!((weight(16) - rest).abs() < 0.000001);
    assert_eq!(weight(8), -0.5);
    assert!(probing_independent_left(weight(8).to_bits()));

    let _ = std::fs::remove_file(path);
}

#[test]
fn rest_probing_lower_writer_validates_lower_model_count() {
    let high = Model::load("../../lm/test.arpa").unwrap();
    let lower = Model::from_arpa_reader(BufReader::new(
        "\\data\\
ngram 1=1

\\1-grams:
-1.0 <unk>

\\end\\
"
        .as_bytes(),
    ))
    .unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-lower-invalid-{}",
        std::process::id()
    ));

    let err = high
        .write_kenlm_rest_probing_binary_with_lower(&path, &[lower])
        .unwrap_err();

    assert!(matches!(
        err,
        KenlmError::RestLowerModelCountMismatch {
            expected: 4,
            actual: 1
        }
    ));
}

#[test]
fn rest_probing_writer_places_rest_fields_without_affecting_scores() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-probing-rest-fields-{}",
        std::process::id()
    ));
    let mutated_path = std::env::temp_dir().join(format!(
        "kenlm-rust-rest-probing-rest-fields-mutated-{}",
        std::process::id()
    ));
    model.write_kenlm_rest_probing_binary(&path).unwrap();

    let layout = probing_binary_layout(&path).unwrap().unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let mut checked_rest_fields = 0usize;
    let mut checked_rest_max_update = false;
    for entry in bytes[layout.unigram_offset..layout.unigram_offset + layout.unigram_size]
        .as_chunks_mut::<PROBING_REST_WEIGHTS_SIZE>()
        .0
    {
        let stored_prob = u32::from_le_bytes(entry[0..4].try_into().unwrap());
        let prob = decode_stored_prob_bits(stored_prob);
        let rest = f32::from_le_bytes(entry[8..12].try_into().unwrap());
        assert!(
            rest >= prob,
            "REST_MAX rest {rest} should be at least stored probability {prob}"
        );
        checked_rest_max_update |= rest > prob;
        entry[8..12].copy_from_slice(&1234.5_f32.to_le_bytes());
        checked_rest_fields += 1;
    }
    for (offset, size) in &layout.middle_table_offsets {
        for entry in bytes[*offset..*offset + *size]
            .as_chunks_mut::<REST_PROBING_MIDDLE_ENTRY_SIZE>()
            .0
        {
            let key = u64::from_le_bytes(entry[0..8].try_into().unwrap());
            if key == 0 {
                continue;
            }
            let stored_prob = u32::from_le_bytes(entry[8..12].try_into().unwrap());
            let prob = decode_stored_prob_bits(stored_prob);
            let rest = f32::from_le_bytes(entry[16..20].try_into().unwrap());
            assert!(
                rest >= prob,
                "REST_MAX rest {rest} should be at least stored probability {prob}"
            );
            checked_rest_max_update |= rest > prob;
            entry[16..20].copy_from_slice(&(-987.25_f32).to_le_bytes());
            checked_rest_fields += 1;
        }
    }
    assert!(checked_rest_fields > 0);
    assert!(
        checked_rest_max_update,
        "fixture should include at least one REST_MAX field raised above its own prob"
    );

    let baseline = Model::load(&path).unwrap();
    std::fs::write(&mutated_path, bytes).unwrap();
    let mutated = Model::load(&mutated_path).unwrap();
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        assert_eq!(
            baseline.score_sentence(sentence, true, true),
            mutated.score_sentence(sentence, true, true),
            "{sentence:?} changed after mutating only REST_PROBING rest fields"
        );
    }
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(mutated_path);
}

#[test]
fn rejects_rust_binary_zero_length_ngram() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(RUST_BINARY_MAGIC_V1);
    bytes.extend_from_slice(&1_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u32.to_le_bytes());

    assert_invalid_rust_binary(bytes);
}

#[test]
fn rejects_rust_binary_ngram_longer_than_order() {
    let bytes = rust_binary_bytes(1, &[(&["a", "b"], -1.0, None)]);

    assert_invalid_rust_binary(bytes);
}

#[test]
fn rejects_rust_binary_duplicate_ngrams() {
    let bytes = rust_binary_bytes(1, &[(&["a"], -1.0, None), (&["a"], -2.0, None)]);

    assert_invalid_rust_binary(bytes);
}

#[test]
fn rejects_truncated_rust_binary_cache() {
    let mut bytes = rust_binary_bytes(1, &[(&["a"], -1.0, None)]);
    bytes.pop();

    assert_invalid_rust_binary(bytes);
}

#[test]
fn rejects_invalid_rust_binary_cache_data() {
    let mut bytes = rust_binary_bytes(1, &[(&["a"], -1.0, None)]);
    let flag_offset = bytes.len() - 1;
    bytes[flag_offset] = 2;

    assert_invalid_rust_binary(bytes);

    let mut bytes = rust_binary_bytes(1, &[(&["a"], -1.0, None)]);
    bytes.push(0);

    assert_invalid_rust_binary(bytes);
}

#[test]
fn bitpack_round_trips_unaligned_values() {
    let mut bytes = [0_u8; 4];
    bitpack_set(&mut bytes, 3, 11, 0b101_1010_0110);
    assert_eq!(bitpack_get(&bytes, 3, 11), 0b101_1010_0110);
    bitpack_set(&mut bytes, 9, 5, 0b1_0011);
    assert_eq!(bitpack_get(&bytes, 9, 5), 0b1_0011);
}

#[test]
fn murmur_hash_is_stable() {
    assert_eq!(murmur_hash64a(b"kenlm", 0), 0x9c865627c7b877ac);
}

/// A model whose words differ in which contexts and backoffs they have.
fn mixed_context_model() -> Model {
    Model::from_arpa_reader(Cursor::new(
        "\\data\\\nngram 1=7\nngram 2=5\nngram 3=2\n\n\\1-grams:\n\
         -2\t<unk>\t0\n0\t<s>\t-0.5\n-1\t</s>\t0\n-1.1\ta\t-0.25\n\
         -1.2\tb\t-0.75\n-1.3\tc\t-0.125\n-1.4\tnever_continued\t-0.375\n\n\
         \\2-grams:\n-0.3\t<s> a\t-0.0625\n-0.4\ta b\t-0.1875\n-0.5\tb c\t-0.4375\n\
         -0.6\tc a\t-0.3125\n-0.7\tb </s>\t0\n\n\
         \\3-grams:\n-0.1\t<s> a b\n-0.2\ta b c\n\n\\end\\\n",
    ))
    .unwrap()
}

#[test]
fn every_binary_format_scores_like_arpa() {
    let model = mixed_context_model();
    let words = ["<s>", "a", "b", "c", "never_continued", "unknown", "</s>"];
    let directory =
        std::env::temp_dir().join(format!("kenlm-binary-scores-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("model");
    type Writer = fn(&Model, &Path) -> crate::model::error::Result<()>;
    let writers: [(&str, Writer); 6] = [
        ("rust", |model, path| model.write_rust_binary(path)),
        ("probing", |model, path| {
            model.write_kenlm_probing_binary(path)
        }),
        ("trie", |model, path| model.write_kenlm_trie_binary(path)),
        ("array", |model, path| {
            model.write_kenlm_array_trie_binary(path, 22)
        }),
        ("quant", |model, path| {
            model.write_kenlm_quant_trie_binary(path, 8, 8)
        }),
        ("quant array", |model, path| {
            model.write_kenlm_quant_array_trie_binary(path, 8, 8, 22)
        }),
    ];
    for (name, write) in writers {
        write(&model, &path).unwrap();
        let binary = Model::load(&path).unwrap();
        // Quantization averages neighbouring values.
        let tolerance = if name.starts_with("quant") {
            0.01
        } else {
            1e-5
        };
        for first in words {
            for second in words {
                for third in words {
                    let sentence = format!("{first} {second} {third}");
                    for bos in [false, true] {
                        let expected = model.full_scores(&sentence, bos, true);
                        let actual = binary.full_scores(&sentence, bos, true);
                        for (expected, actual) in expected.iter().zip(&actual) {
                            assert!(
                                (expected.log_prob - actual.log_prob).abs() < tolerance
                                    && expected.ngram_length == actual.ngram_length
                                    && expected.oov == actual.oov,
                                "{name}: {sentence:?} bos={bos}: {expected:?} != {actual:?}"
                            );
                        }
                    }
                }
            }
        }
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn arpa_and_sentences_keep_unicode_spaces_inside_tokens() {
    let model = Model::from_arpa_reader(Cursor::new(
        "\\data\\\nngram 1=4\n\n\\1-grams:\n-1\t<unk>\n-1\t<s>\n-1\t</s>\n-0.5\t1\u{a0}000\n\n\\end\\\n",
    ))
    .unwrap();
    let scores = model.full_scores("1\u{a0}000", false, false);
    assert_eq!(scores.len(), 1);
    assert!(!scores[0].oov);
    assert_eq!(scores[0].log_prob, -0.5);
}

fn test_directory(name: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!("kenlm-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

/// Overwriting in place makes some file systems flush to disk every time.
fn replace_file(path: &Path, bytes: &[u8]) {
    fs::remove_file(path).unwrap();
    fs::write(path, bytes).unwrap();
}

/// Damaged files must fail or score something, but never panic, hang or
/// reserve memory for counts that cannot be true.
#[test]
fn damaged_binaries_do_not_panic() {
    let model = mixed_context_model();
    let directory = test_directory("damaged");
    let path = directory.join("model");
    type Writer = fn(&Model, &Path) -> crate::model::error::Result<()>;
    let writers: [Writer; 5] = [
        |model, path| model.write_kenlm_probing_binary(path),
        |model, path| model.write_kenlm_rest_probing_binary(path),
        |model, path| model.write_kenlm_trie_binary(path),
        |model, path| model.write_kenlm_quant_array_trie_binary(path, 3, 3, 22),
        |model, path| model.write_rust_binary(path),
    ];
    for write in writers {
        write(&model, &path).unwrap();
        let original = fs::read(&path).unwrap();
        for length in (0..original.len()).step_by(7) {
            replace_file(&path, &original[..length]);
            assert!(Model::load(&path).is_err(), "length {length}");
        }
        // Every header byte matters; sample the tables behind it.
        for position in (0..160).chain((160..original.len()).step_by(5)) {
            for value in [0, 0xff] {
                let mut damaged = original.clone();
                damaged[position] = value;
                replace_file(&path, &damaged);
                if let Ok(damaged) = Model::load(&path) {
                    damaged.full_scores("a b c a unknown", true, true);
                }
            }
        }
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn rust_binary_checksum_detects_every_changed_byte() {
    let directory = test_directory("checksum");
    let path = directory.join("model");
    mixed_context_model().write_rust_binary(&path).unwrap();
    let original = fs::read(&path).unwrap();
    for position in 0..original.len() {
        let mut damaged = original.clone();
        damaged[position] ^= 1;
        replace_file(&path, &damaged);
        assert!(Model::load(&path).is_err(), "position {position}");
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn load_methods_agree_and_mapped_models_survive_replacement() {
    let directory = test_directory("load-methods");
    let path = directory.join("model");
    let model = mixed_context_model();
    model.write_kenlm_probing_binary(&path).unwrap();
    let expected = model.score_sentence("a b c", true, true);
    let loaded = [
        LoadMethod::Lazy,
        LoadMethod::PopulateOrLazy,
        LoadMethod::PopulateOrRead,
        LoadMethod::Read,
        LoadMethod::ParallelRead,
    ]
    .map(|load_method| {
        let config = Config {
            load_method,
            ..Config::default()
        };
        Model::load_with_config(&path, &config).unwrap()
    });

    let other = Model::from_arpa_reader(Cursor::new(
        "\\data\\\nngram 1=3\n\n\\1-grams:\n-1\t<unk>\n-1\t<s>\n-1\t</s>\n\n\\end\\\n",
    ))
    .unwrap();
    other.write_kenlm_probing_binary(&path).unwrap();
    for model in &loaded {
        assert!((model.score_sentence("a b c", true, true) - expected).abs() < 1e-5);
    }
    // No temporary files are left behind.
    assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn binary_models_refuse_conversion() {
    let directory = test_directory("conversion");
    let path = directory.join("model");
    mixed_context_model()
        .write_kenlm_trie_binary(&path)
        .unwrap();
    let binary = Model::load(&path).unwrap();
    let output = directory.join("output");
    assert!(matches!(
        binary.write_rust_binary(&output),
        Err(KenlmError::UnsupportedBinaryLayout(_))
    ));
    assert!(binary.write_kenlm_probing_binary(&output).is_err());
    assert!(!output.exists());
    fs::remove_dir_all(&directory).unwrap();
}

/// Writes `model` as every kind of trie, with vocabulary strings.
fn write_all_tries(model: &Model, directory: &Path) -> Vec<std::path::PathBuf> {
    let paths = ["trie", "quant", "array", "quant-array"].map(|name| directory.join(name));
    model.write_kenlm_trie_binary(&paths[0]).unwrap();
    model
        .write_kenlm_quant_trie_binary(&paths[1], 8, 8)
        .unwrap();
    model.write_kenlm_array_trie_binary(&paths[2], 32).unwrap();
    model
        .write_kenlm_quant_array_trie_binary(&paths[3], 8, 8, 32)
        .unwrap();
    paths.to_vec()
}

/// Sentences with n-grams of `lm/test.arpa`, also those without their context.
const SCORED: [&str; 6] = [
    "looking on a little more loin",
    "also would consider higher looking",
    "to look a",
    "<unk> however <unk>",
    "the rest of it",
    "zzz qqq",
];

#[test]
fn tries_list_the_ngrams_of_their_arpa_file() {
    let directory = test_directory("trie-ngrams");
    for arpa in ["../../lm/test.arpa", "../../lm/test_nounk.arpa"] {
        let model = Model::load(arpa).unwrap();
        let expected = model.ngrams().unwrap();
        for path in write_all_tries(&model, &directory) {
            let trie = Model::load(&path).unwrap();
            let entries = trie.ngrams().unwrap();
            let exact = path.ends_with("trie") || path.ends_with("array");
            let by_words = entries
                .iter()
                .map(|entry| (entry.words.clone(), entry))
                .collect::<std::collections::HashMap<_, _>>();
            let backoff = |entry: &NGramEntry| entry.backoff.unwrap_or(0.0);
            for expected in &expected {
                let entry = by_words[&expected.words];
                if exact {
                    assert!((entry.log_prob - expected.log_prob).abs() < 1e-6);
                    assert!((backoff(entry) - backoff(expected)).abs() < 1e-6);
                }
            }
            // The others are `<unk>`, which binary files add, and the missing
            // contexts of n-grams, which do not back off.
            let known = expected
                .iter()
                .map(|entry| &entry.words)
                .collect::<std::collections::HashSet<_>>();
            for entry in entries.iter().filter(|entry| !known.contains(&entry.words)) {
                assert!(entry.words == ["<unk>"] || backoff(entry) == 0.0);
            }
            for sentence in SCORED {
                let left = trie.score_sentence(sentence, true, true);
                let right = model.score_sentence(sentence, true, true);
                let tolerance = if exact { 1e-4 } else { 0.5 };
                assert!(
                    (left - right).abs() < tolerance,
                    "{sentence}: {left} {right}"
                );
            }

            // The ARPA file of the trie scores like the trie, also when quantized.
            let mut arpa_text = Vec::new();
            trie.write_arpa(&mut arpa_text).unwrap();
            let written = directory.join("written.arpa");
            fs::write(&written, &arpa_text).unwrap();
            let reloaded = Model::load(&written).unwrap();
            for sentence in SCORED {
                let left = trie.score_sentence(sentence, true, true);
                let right = reloaded.score_sentence(sentence, true, true);
                assert!((left - right).abs() < 1e-4, "{sentence}: {left} {right}");
            }
        }
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn binary_files_keep_ngrams_whose_context_is_missing() {
    let directory = test_directory("missing-contexts");
    let arpa = "../../lm/test.arpa";
    let model = Model::load(arpa).unwrap();
    let mut paths = write_all_tries(&model, &directory)[..1].to_vec();
    paths.push(directory.join("array"));
    model.write_kenlm_array_trie_binary(&paths[1], 32).unwrap();
    for (name, format) in [
        ("probing", BinaryFormat::Probing { multiplier: 1.5 }),
        (
            "converted-trie",
            BinaryFormat::Trie {
                quantization: None,
                pointer_bits: None,
            },
        ),
    ] {
        let path = directory.join(name);
        convert_model(arpa, &path, format, true, &Config::default()).unwrap();
        paths.push(path);
    }
    paths.push(directory.join("rest"));
    model.write_kenlm_rest_probing_binary(&paths[4]).unwrap();
    for path in &paths {
        let binary = Model::load(path).unwrap();
        for sentence in SCORED {
            let left = binary.score_sentence(sentence, true, true);
            let right = model.score_sentence(sentence, true, true);
            assert!(
                (left - right).abs() < 1e-4,
                "{}: {sentence}: {left} {right}",
                path.display()
            );
        }
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn binary_models_without_ngram_words_refuse_to_list_them() {
    let directory = test_directory("no-ngram-words");
    let model = Model::load("../../lm/test.arpa").unwrap();
    let probing = directory.join("probing");
    model.write_kenlm_probing_binary(&probing).unwrap();
    assert!(matches!(
        Model::load(&probing).unwrap().ngrams(),
        Err(KenlmError::UnsupportedBinaryLayout(_))
    ));
    let bare = directory.join("bare");
    model
        .write_kenlm_trie_binary_with_options(&bare, false)
        .unwrap();
    let bare = Model::load(&bare).unwrap();
    assert!(matches!(
        bare.ngrams(),
        Err(KenlmError::MissingBinaryVocabulary)
    ));
    assert!(bare.write_arpa(Vec::new()).is_err());
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn bit_access_matches_a_bitwise_reference() {
    let data = (0..40_u32)
        .map(|index| (index.wrapping_mul(97) ^ (index << 3)) as u8)
        .collect::<Vec<_>>();
    for width in 0..=64 {
        for offset in 0..=data.len() * 8 - width {
            let expected = (0..width).fold(0_u64, |value, bit| {
                let position = offset + bit;
                value | (u64::from((data[position / 8] >> (position % 8)) & 1) << bit)
            });
            assert_eq!(bitpack_get(&data, offset, width), expected);

            // Writes change these bits and no others.
            let mut written = data.clone();
            bitpack_set(&mut written, offset, width, !expected);
            for position in 0..data.len() * 8 {
                let bit = |bytes: &[u8]| (bytes[position / 8] >> (position % 8)) & 1;
                let inside = (offset..offset + width).contains(&position);
                assert_eq!(bit(&data) != bit(&written), inside);
            }
        }
    }
}

#[test]
fn version_one_rust_binaries_still_load_and_reject_huge_orders() {
    let directory = test_directory("rust-v1");
    let path = directory.join("model");
    let model = mixed_context_model();
    model.write_rust_binary(&path).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    bytes.truncate(bytes.len() - 8);
    bytes[..RUST_BINARY_MAGIC_V1.len()].copy_from_slice(RUST_BINARY_MAGIC_V1);
    replace_file(&path, &bytes);
    let loaded = Model::load(&path).unwrap();
    assert_eq!(
        loaded.score_sentence("a b c", true, true),
        model.score_sentence("a b c", true, true)
    );

    let order = RUST_BINARY_MAGIC_V1.len();
    bytes[order..order + 4].copy_from_slice(&0x1000_0000_u32.to_le_bytes());
    replace_file(&path, &bytes);
    assert!(matches!(
        Model::load(&path),
        Err(KenlmError::InvalidRustBinary)
    ));
    fs::remove_dir_all(&directory).unwrap();
}

/// Converts an ARPA file with and without a model in memory. Returns whether the
/// file could be converted while reading it.
fn assert_conversions_agree(directory: &Path, arpa: &Path) -> bool {
    let (converted, expected) = (directory.join("converted"), directory.join("expected"));
    let config = Config::default();
    let model = Model::load(arpa).unwrap();
    let probing = BinaryFormat::Probing { multiplier: 1.5 };
    convert_model(arpa, &converted, probing, true, &config).unwrap();
    model.write_kenlm_probing_binary(&expected).unwrap();
    assert!(fs::read(&converted).unwrap() == fs::read(&expected).unwrap());
    for quantization in [None, Some((5, 4))] {
        for pointer_bits in [None, Some(3)] {
            let format = BinaryFormat::Trie {
                quantization,
                pointer_bits,
            };
            convert_model(arpa, &converted, format, false, &config).unwrap();
            match (quantization, pointer_bits) {
                (None, None) => model.write_kenlm_trie_binary_with_options(&expected, false),
                (None, Some(pointer)) => {
                    model.write_kenlm_array_trie_binary_with_options(&expected, pointer, false)
                }
                (Some((prob, backoff)), None) => model
                    .write_kenlm_quant_trie_binary_with_options(&expected, prob, backoff, false),
                (Some((prob, backoff)), Some(pointer)) => model
                    .write_kenlm_quant_array_trie_binary_with_options(
                        &expected, prob, backoff, pointer, false,
                    ),
            }
            .unwrap();
            assert!(fs::read(&converted).unwrap() == fs::read(&expected).unwrap());
        }
    }
    let Ok((mut stream, unigrams)) = ArpaStream::open(arpa, -100.0) else {
        return false;
    };
    stream_probing_binary(&mut stream, &unigrams, 1.5, true).is_ok() && stream.finish().is_ok()
}

#[test]
fn conversion_while_reading_gives_the_same_files() {
    let directory = test_directory("convert");
    let arpa = directory.join("model.arpa");
    let regular = "\\data\\\nngram 1=4\nngram 2=3\nngram 3=2\n\n\\1-grams:\n-1\t<unk>\n\
        -1\t<s>\t-0.5\n-2\ta\t-0.25\n-1.5\tb\t0\n\n\\2-grams:\n-0.5\t<s> a\t-0.1\n\
        -0.75\ta b\t-0.2\n-0.3\tb b\n\n\\3-grams:\n-0.1\t<s> a b\n-0.2\ta b b\n\n\\end\\\n";
    fs::write(&arpa, regular).unwrap();
    assert!(assert_conversions_agree(&directory, &arpa));

    let irregular = [
        // A repeated n-gram.
        regular.replace("-0.3\tb b", "-0.3\ta b"),
        // Words without a unigram.
        regular.replace("-0.3\tb b", "-0.3\tx b"),
        // Counts that are missing.
        regular.replace("ngram 2=3\n", ""),
        // A repeated unigram.
        regular.replace("-1\t<s>\t-0.5", "-1\ta\t-0.5"),
    ];
    for text in irregular {
        assert_ne!(text, regular);
        fs::write(&arpa, &text).unwrap();
        assert!(!assert_conversions_agree(&directory, &arpa), "{text}");
    }
    // Trigrams without the bigram that ends them need it as a blank, which only
    // a model can add. The fixtures have such too.
    let pruned = regular
        .replace("ngram 2=3", "ngram 2=2")
        .replace("-0.3\tb b\n", "");
    fs::write(&arpa, &pruned).unwrap();
    assert!(!assert_conversions_agree(&directory, &arpa));

    for fixture in ["../../lm/test.arpa", "../../lm/test_nounk.arpa"] {
        assert!(!assert_conversions_agree(&directory, Path::new(fixture)));
    }
    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn conversion_reports_damaged_files_without_using_their_counts() {
    let directory = test_directory("convert-damaged");
    let arpa = directory.join("model.arpa");
    let text = "\\data\\\nngram 1=99999999999999\n\n\\1-grams:\n-1\ta\n\n\\end\\\n";
    fs::write(&arpa, text).unwrap();
    let output = directory.join("output");
    let error = convert_model(
        &arpa,
        &output,
        BinaryFormat::Probing { multiplier: 1.5 },
        true,
        &Config::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("count mismatch"), "{error}");
    assert!(!output.exists());
    fs::remove_dir_all(&directory).unwrap();
}
