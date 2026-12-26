use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use kenlm_core::format::{ModelType, read_binary_metadata, trie_binary_layout};

const BINARY_MAGIC_BYTES: &[u8] = b"mmap lm http://kheafield.com/code format version 5\n\0";
const BINARY_SANITY_SIZE: usize = 88;
const FIXED_WIDTH_PARAMETERS_SIZE: usize = 20;
const TRIE_UNIGRAM_ENTRY_SIZE: usize = 16;
const TRIE_MIDDLE_VALUE_BITS: usize = 63;
const TRIE_LONGEST_VALUE_BITS: usize = 31;

#[test]
fn synthetic_trie_header_is_recognized_as_metadata() {
    let path = temp_path("metadata");
    write_synthetic_trie(&path, 3, true, 1, &[10, 20, 30], 0);

    let metadata = read_binary_metadata(&path)
        .expect("synthetic TRIE metadata should be readable")
        .expect("synthetic header should be recognized as a KenLM binary");

    assert_eq!(metadata.order, 3);
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert!(metadata.has_vocabulary);
    assert_eq!(metadata.search_version, 1);
    assert_eq!(metadata.counts, vec![10, 20, 30]);

    let _ = std::fs::remove_file(path);
}

#[test]
fn computes_synthetic_trie_mmap_layout() {
    let path = temp_path("layout");
    let counts = [10_u64, 20, 30];
    let expected = expected_trie_layout(&counts);
    write_synthetic_trie(&path, 3, true, 1, &counts, expected.vocab_string_offset);

    let layout = trie_binary_layout(&path)
        .expect("synthetic TRIE layout should be computable")
        .expect("synthetic TRIE header should have a layout");

    assert_eq!(layout.header_offset, 0);
    assert_eq!(layout.vocab_offset, expected.vocab_offset);
    assert_eq!(layout.vocab_size, expected.vocab_size);
    assert_eq!(layout.search_offset, expected.search_offset);
    assert_eq!(layout.search_size, expected.search_size);
    assert_eq!(layout.vocab_string_offset, expected.vocab_string_offset);
    assert_eq!(layout.unigram_offset, expected.search_offset);
    assert_eq!(layout.unigram_size, expected.unigram_size);
    assert_eq!(layout.middle_offsets, expected.middle_offsets);
    assert_eq!(layout.longest_offset, expected.longest_offset);

    let _ = std::fs::remove_file(path);
}

#[test]
fn rejects_unsupported_trie_search_version_as_metadata_only() {
    let path = temp_path("unsupported-version");
    write_synthetic_trie(&path, 3, true, 7, &[10, 20, 30], 0);

    let metadata = read_binary_metadata(&path)
        .expect("synthetic TRIE metadata should be readable")
        .expect("synthetic header should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert_eq!(metadata.search_version, 7);

    let error = trie_binary_layout(&path).expect_err("unsupported TRIE layout should be reported");
    assert!(
        error
            .to_string()
            .contains("TRIE search version 7 is unsupported"),
        "{error}"
    );

    let _ = std::fs::remove_file(path);
}

#[derive(Debug)]
struct ExpectedTrieLayout {
    vocab_offset: usize,
    vocab_size: usize,
    search_offset: usize,
    search_size: usize,
    vocab_string_offset: usize,
    unigram_size: usize,
    middle_offsets: Vec<(usize, usize)>,
    longest_offset: Option<(usize, usize)>,
}

fn expected_trie_layout(counts: &[u64]) -> ExpectedTrieLayout {
    let order = counts.len();
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let vocab_size = size_of::<u64>() + counts[0] as usize * size_of::<u64>();
    let search_offset = header_size + vocab_size;
    let unigram_size = (counts[0] as usize + 2) * TRIE_UNIGRAM_ENTRY_SIZE;
    let mut cursor = search_offset + unigram_size;
    let mut middle_offsets = Vec::new();

    if order > 2 {
        for order_idx in 1..order - 1 {
            let size = trie_bitpacked_size(
                counts[order_idx] as usize,
                counts[0],
                TRIE_MIDDLE_VALUE_BITS + required_bits(counts[order_idx + 1]) as usize,
            );
            middle_offsets.push((cursor, size));
            cursor += size;
        }
    }

    let longest_offset = if order >= 2 {
        let size = trie_bitpacked_size(
            counts[order - 1] as usize,
            counts[0],
            TRIE_LONGEST_VALUE_BITS,
        );
        let offset = cursor;
        cursor += size;
        Some((offset, size))
    } else {
        None
    };

    ExpectedTrieLayout {
        vocab_offset: header_size,
        vocab_size,
        search_offset,
        search_size: cursor - search_offset,
        vocab_string_offset: cursor,
        unigram_size,
        middle_offsets,
        longest_offset,
    }
}

fn write_synthetic_trie(
    path: &Path,
    order: u8,
    has_vocabulary: bool,
    search_version: u32,
    counts: &[u64],
    min_len: usize,
) {
    assert_eq!(usize::from(order), counts.len());
    let mut bytes = vec![0_u8; BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12].copy_from_slice(&2_u32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = u8::from(has_vocabulary);
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20]
        .copy_from_slice(&search_version.to_le_bytes());
    for count in counts {
        bytes.extend_from_slice(&count.to_le_bytes());
    }
    bytes.resize(bytes.len().max(min_len), 0);
    std::fs::write(path, bytes).expect("failed to write synthetic TRIE binary");
}

fn trie_bitpacked_size(entries: usize, max_vocab: u64, remaining_bits: usize) -> usize {
    let total_bits = required_bits(max_vocab) as usize + remaining_bits;
    ((entries + 1) * total_bits).div_ceil(8) + size_of::<u64>()
}

fn required_bits(mut max_value: u64) -> u8 {
    if max_value == 0 {
        return 0;
    }
    let mut bits = 1_u8;
    max_value >>= 1;
    while max_value != 0 {
        bits += 1;
        max_value >>= 1;
    }
    bits
}

fn align8(value: usize) -> usize {
    value.next_multiple_of(8)
}

fn temp_path(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock should be after the Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "kenlm-core-trie-mmap-{name}-{}-{nonce}.binary",
        std::process::id()
    ))
}
