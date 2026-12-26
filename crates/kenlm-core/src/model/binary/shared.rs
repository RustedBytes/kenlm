use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use crate::model::binary::layout::{advance, table_size};
use crate::model::binary::types::{
    ModelType, ProbingLongestEntry, ProbingMiddleEntry, ProbingScoredEntry,
};
use crate::model::error::{KenlmError, Result};
#[cfg(feature = "bzip2")]
use bzip2::read::BzDecoder;
#[cfg(feature = "gzip")]
use flate2::read::GzDecoder;
#[cfg(feature = "xz")]
use xz2::read::XzDecoder;
#[cfg(feature = "zstd")]
use zstd::stream::read::Decoder as ZstdDecoder;

pub(crate) const BINARY_MAGIC_PREFIX: &[u8] = b"mmap lm http://kheafield.com/code format version";
pub(crate) const RUST_BINARY_MAGIC_V1: &[u8] = b"kenlm-rust-cache-v1\n";
pub(crate) const RUST_BINARY_MAGIC: &[u8] = b"kenlm-rust-cache-v2\n";
pub(crate) const BINARY_MAGIC_BYTES: &[u8] =
    b"mmap lm http://kheafield.com/code format version 5\n\0";
pub(crate) const BINARY_SANITY_SIZE: usize = 88;
pub(crate) const BINARY_SANITY_MAGIC_SIZE: usize = 56;
pub(crate) const FIXED_WIDTH_PARAMETERS_SIZE: usize = 20;
pub(crate) const PROBING_VOCAB_HEADER_SIZE: usize = 8;
pub(crate) const PROBING_VOCAB_ENTRY_SIZE: usize = 12;
pub(crate) const PROBING_PROB_BACKOFF_SIZE: usize = 8;
pub(crate) const PROBING_REST_WEIGHTS_SIZE: usize = 12;
pub(crate) const PROBING_MIDDLE_ENTRY_SIZE: usize = 16;
pub(crate) const REST_PROBING_MIDDLE_ENTRY_SIZE: usize = 20;
pub(crate) const PROBING_LONGEST_ENTRY_SIZE: usize = 12;
pub(crate) const TRIE_UNIGRAM_ENTRY_SIZE: usize = 16;
pub(crate) const TRIE_MIDDLE_VALUE_BITS: usize = 63;
pub(crate) const TRIE_LONGEST_VALUE_BITS: usize = 31;
/// Largest number of bits C++ KenLM accepts for quantized values.
pub(crate) const MAX_QUANT_BITS: u8 = 25;
pub(crate) const QUANT_TRIE_VERSION: u8 = 2;
pub(crate) const ARRAY_TRIE_VERSION: u8 = 0;

pub(crate) fn open_arpa_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    let extension = path.extension().and_then(|ext| ext.to_str());
    let reader: Box<dyn Read> = match extension {
        #[cfg(feature = "gzip")]
        Some("gz") => Box::new(GzDecoder::new(file)),
        #[cfg(feature = "bzip2")]
        Some("bz2") => Box::new(BzDecoder::new(file)),
        #[cfg(feature = "xz")]
        Some("xz") => Box::new(XzDecoder::new(file)),
        #[cfg(feature = "zstd")]
        Some("zst" | "zstd") => Box::new(ZstdDecoder::new(file)?),
        Some(ext) if compressed_extension_disabled(ext) => {
            return Err(KenlmError::UnsupportedCompressedArpa {
                extension: ext.to_owned(),
            });
        }
        _ => Box::new(file),
    };
    Ok(Box::new(BufReader::new(reader)))
}

fn compressed_extension_disabled(extension: &str) -> bool {
    match extension {
        "gz" => !cfg!(feature = "gzip"),
        "bz2" => !cfg!(feature = "bzip2"),
        "xz" => !cfg!(feature = "xz"),
        "zst" | "zstd" => !cfg!(feature = "zstd"),
        _ => false,
    }
}

pub(crate) fn parse_section_header(line: &str) -> Option<usize> {
    let suffix = line.strip_prefix('\\')?.strip_suffix("-grams:")?;
    suffix.parse::<usize>().ok()
}

pub(crate) fn parse_count_line(line: &str) -> std::result::Result<Option<(usize, usize)>, String> {
    let Some(rest) = line.strip_prefix("ngram ") else {
        return Ok(None);
    };
    let Some((order, count)) = rest.split_once('=') else {
        return Err(format!("invalid ngram count line {line:?}"));
    };
    let order = order
        .parse::<usize>()
        .map_err(|_| format!("invalid ngram order {order:?}"))?;
    let count = count
        .parse::<usize>()
        .map_err(|_| format!("invalid ngram count {count:?}"))?;
    Ok(Some((order, count)))
}

pub(crate) fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

pub(crate) fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset + 8)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

pub(crate) fn read_f32(bytes: &[u8], offset: usize) -> Option<f32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(f32::from_le_bytes(slice.try_into().ok()?))
}

pub(crate) fn align8(value: usize) -> usize {
    value.next_multiple_of(8)
}

pub(crate) fn write_kenlm_sanity(bytes: &mut [u8]) -> Result<()> {
    if bytes.len() < BINARY_SANITY_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }

    bytes[..BINARY_SANITY_SIZE].fill(0);
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);

    let sanity = &mut bytes[BINARY_SANITY_MAGIC_SIZE..BINARY_SANITY_SIZE];
    sanity[0..4].copy_from_slice(&0.0_f32.to_le_bytes());
    sanity[4..8].copy_from_slice(&1.0_f32.to_le_bytes());
    sanity[8..12].copy_from_slice(&(-0.5_f32).to_le_bytes());
    sanity[12..16].copy_from_slice(&1_u32.to_le_bytes());
    sanity[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    sanity[20..24].copy_from_slice(&0_u32.to_le_bytes());
    sanity[24..32].copy_from_slice(&1_u64.to_le_bytes());

    Ok(())
}

pub(crate) fn probing_buckets(entries: u64, probing_multiplier: f32) -> Result<u64> {
    if !probing_multiplier.is_finite() || probing_multiplier < 1.0 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(((probing_multiplier * entries as f32) as u64).max(entries.saturating_add(1)))
}

pub(crate) fn probing_vocab_size(entries: u64, probing_multiplier: f32) -> Result<usize> {
    let buckets = probing_buckets(entries, probing_multiplier)?;
    advance(
        align8(PROBING_VOCAB_HEADER_SIZE),
        table_size(buckets, 0, PROBING_VOCAB_ENTRY_SIZE)?,
    )
}

pub(crate) fn probing_vocab_table_bucket_count(table_bytes: &[u8]) -> Result<usize> {
    if table_bytes.is_empty() || !table_bytes.len().is_multiple_of(PROBING_VOCAB_ENTRY_SIZE) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(table_bytes.len() / PROBING_VOCAB_ENTRY_SIZE)
}

pub(crate) fn probing_weights_size(model_type: ModelType) -> Result<usize> {
    match model_type {
        ModelType::Probing => Ok(PROBING_PROB_BACKOFF_SIZE),
        ModelType::RestProbing => Ok(PROBING_REST_WEIGHTS_SIZE),
        other => Err(KenlmError::UnsupportedBinaryLayout(format!(
            "hashed search weights are not supported for {other:?}"
        ))),
    }
}

pub(crate) fn probing_middle_entry_size(model_type: ModelType) -> Result<usize> {
    match model_type {
        ModelType::Probing => Ok(PROBING_MIDDLE_ENTRY_SIZE),
        ModelType::RestProbing => Ok(REST_PROBING_MIDDLE_ENTRY_SIZE),
        other => Err(KenlmError::UnsupportedBinaryLayout(format!(
            "hashed search entries are not supported for {other:?}"
        ))),
    }
}

fn probing_table_bucket_count(table_bytes: &[u8], entry_size: usize) -> Result<usize> {
    if table_bytes.is_empty() || !table_bytes.len().is_multiple_of(entry_size) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(table_bytes.len() / entry_size)
}

pub(crate) fn probing_table_lookup<T>(
    table_bytes: &[u8],
    entry_size: usize,
    key: u64,
    read_entry: impl Fn(&[u8], usize) -> Result<T>,
) -> Result<Option<T>>
where
    T: ProbingKeyed,
{
    if key == 0 {
        return Ok(None);
    }
    let buckets = probing_table_bucket_count(table_bytes, entry_size)?;
    let mut bucket = (key % buckets as u64) as usize;
    for _ in 0..buckets {
        let offset = bucket * entry_size;
        let entry = read_entry(table_bytes, offset)?;
        if entry.key() == 0 {
            return Ok(None);
        }
        if entry.key() == key {
            return Ok(Some(entry));
        }
        bucket += 1;
        if bucket == buckets {
            bucket = 0;
        }
    }
    Ok(None)
}

pub(crate) trait ProbingKeyed {
    fn key(&self) -> u64;
}

impl ProbingKeyed for ProbingMiddleEntry {
    fn key(&self) -> u64 {
        self.key
    }
}

impl ProbingKeyed for ProbingLongestEntry {
    fn key(&self) -> u64 {
        self.key
    }
}

impl ProbingKeyed for ProbingScoredEntry {
    fn key(&self) -> u64 {
        self.key
    }
}
