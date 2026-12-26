use crate::model::binary::shared::{
    PROBING_LONGEST_ENTRY_SIZE, PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE,
    PROBING_REST_WEIGHTS_SIZE, PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE,
    REST_PROBING_MIDDLE_ENTRY_SIZE, probing_table_lookup, probing_vocab_table_bucket_count,
    read_f32, read_u32, read_u64,
};
use crate::model::binary::types::{
    ProbingLongestEntry, ProbingMiddleEntry, ProbingProbBackoff, ProbingScoredEntry,
    ProbingVocabEntry, ProbingVocabHeader, ProbingWeights,
};
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;

/// Reads the header of a probing vocabulary.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_header(vocab_bytes: &[u8]) -> Result<ProbingVocabHeader> {
    if vocab_bytes.len() < PROBING_VOCAB_HEADER_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(ProbingVocabHeader {
        version: read_u32(vocab_bytes, 0).ok_or(KenlmError::InvalidBinaryHeader)?,
        bound: read_u32(vocab_bytes, 4).ok_or(KenlmError::InvalidBinaryHeader)?,
    })
}

/// Number of buckets in a probing vocabulary.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_bucket_count(vocab_bytes: &[u8]) -> Result<usize> {
    if vocab_bytes.len() < PROBING_VOCAB_HEADER_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    probing_vocab_table_bucket_count(&vocab_bytes[PROBING_VOCAB_HEADER_SIZE..])
}

/// Returns the id of a word in a probing vocabulary, 0 if it is unknown.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_lookup(vocab_bytes: &[u8], word: &str) -> Result<u32> {
    probing_vocab_lookup_bytes(vocab_bytes, word.as_bytes())
}

/// Like [`probing_vocab_lookup`] for the bytes of a word.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_lookup_bytes(vocab_bytes: &[u8], word: &[u8]) -> Result<u32> {
    let key = murmur_hash64a(word, 0);
    Ok(probing_vocab_lookup_hash(vocab_bytes, key)?.unwrap_or(0))
}

/// Returns the id for the [hash](murmur_hash64a) of a word.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_lookup_hash(vocab_bytes: &[u8], key: u64) -> Result<Option<u32>> {
    if vocab_bytes.len() < PROBING_VOCAB_HEADER_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    probing_vocab_table_lookup(&vocab_bytes[PROBING_VOCAB_HEADER_SIZE..], key)
}

/// Like [`probing_vocab_lookup_hash`] for a vocabulary without its header.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_vocab_table_lookup(table_bytes: &[u8], key: u64) -> Result<Option<u32>> {
    if key == 0 {
        return Ok(None);
    }
    let buckets = probing_vocab_table_bucket_count(table_bytes)?;
    let mut bucket = (key % buckets as u64) as usize;
    for _ in 0..buckets {
        let offset = bucket * PROBING_VOCAB_ENTRY_SIZE;
        let found = read_u64(table_bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?;
        if found == 0 {
            return Ok(None);
        }
        if found == key {
            return read_u32(table_bytes, offset + 8)
                .map(Some)
                .ok_or(KenlmError::InvalidBinaryHeader);
        }
        bucket += 1;
        if bucket == buckets {
            bucket = 0;
        }
    }
    Ok(None)
}

/// Reads a bucket of a vocabulary without its header.
///
/// # Errors
///
/// Fails if there is no such bucket.
pub fn probing_vocab_table_entry(table_bytes: &[u8], bucket: usize) -> Result<ProbingVocabEntry> {
    let buckets = probing_vocab_table_bucket_count(table_bytes)?;
    if bucket >= buckets {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let offset = bucket * PROBING_VOCAB_ENTRY_SIZE;
    Ok(ProbingVocabEntry {
        key: read_u64(table_bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
        value: read_u32(table_bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?,
    })
}

/// Reads the scores of a unigram from the unigram table.
///
/// # Errors
///
/// Fails if there is no such word.
pub fn probing_unigram(search_bytes: &[u8], word: u32) -> Result<ProbingProbBackoff> {
    let offset = word as usize * PROBING_PROB_BACKOFF_SIZE;
    Ok(ProbingProbBackoff {
        prob: read_f32(search_bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
        backoff: read_f32(search_bytes, offset + 4).ok_or(KenlmError::InvalidBinaryHeader)?,
    })
}

/// Finds an n-gram that is neither a unigram nor of the highest order.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_middle_table_lookup(
    table_bytes: &[u8],
    key: u64,
) -> Result<Option<ProbingProbBackoff>> {
    probing_table_lookup(
        table_bytes,
        PROBING_MIDDLE_ENTRY_SIZE,
        key,
        |bytes, offset| {
            Ok(ProbingMiddleEntry {
                key: read_u64(bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
                value: ProbingProbBackoff {
                    prob: decode_stored_prob_bits(
                        read_u32(bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?,
                    ),
                    backoff: read_f32(bytes, offset + 12).ok_or(KenlmError::InvalidBinaryHeader)?,
                },
            })
        },
    )
    .map(|entry| entry.map(|entry| entry.value))
}

/// Finds the log10 probability of an n-gram of the highest order.
///
/// # Errors
///
/// Fails if the table is damaged.
pub fn probing_longest_table_lookup(table_bytes: &[u8], key: u64) -> Result<Option<f32>> {
    probing_table_lookup(
        table_bytes,
        PROBING_LONGEST_ENTRY_SIZE,
        key,
        |bytes, offset| {
            Ok(ProbingLongestEntry {
                key: read_u64(bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
                prob: decode_stored_prob_bits(
                    read_u32(bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?,
                ),
            })
        },
    )
    .map(|entry| entry.map(|entry| entry.prob))
}

pub(crate) fn probing_middle_table_lookup_weights(
    table_bytes: &[u8],
    key: u64,
    rest: bool,
) -> Result<Option<(ProbingWeights, bool)>> {
    let entry_size = if rest {
        REST_PROBING_MIDDLE_ENTRY_SIZE
    } else {
        PROBING_MIDDLE_ENTRY_SIZE
    };
    probing_table_lookup(table_bytes, entry_size, key, |bytes, offset| {
        let stored_prob = read_u32(bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?;
        Ok(ProbingScoredEntry {
            key: read_u64(bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
            value: ProbingWeights {
                prob: decode_stored_prob_bits(stored_prob),
                backoff: read_f32(bytes, offset + 12).ok_or(KenlmError::InvalidBinaryHeader)?,
                rest: if rest {
                    read_f32(bytes, offset + 16).ok_or(KenlmError::InvalidBinaryHeader)?
                } else {
                    decode_stored_prob_bits(stored_prob)
                },
            },
            independent_left: probing_independent_left(stored_prob),
        })
    })
    .map(|entry| entry.map(|entry| (entry.value, entry.independent_left)))
}

pub(crate) fn probing_unigram_scored(
    search_bytes: &[u8],
    word: u32,
    rest: bool,
) -> Result<(ProbingWeights, bool)> {
    let offset = word as usize
        * if rest {
            PROBING_REST_WEIGHTS_SIZE
        } else {
            PROBING_PROB_BACKOFF_SIZE
        };
    let stored_prob = read_u32(search_bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?;
    let prob = decode_stored_prob_bits(stored_prob);
    Ok((
        ProbingWeights {
            prob,
            backoff: read_f32(search_bytes, offset + 4).ok_or(KenlmError::InvalidBinaryHeader)?,
            rest: if rest {
                read_f32(search_bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?
            } else {
                prob
            },
        },
        probing_independent_left(stored_prob),
    ))
}

/// Extends the key of an n-gram by the word before it. The key of a unigram is
/// its word id.
pub fn probing_combine_word_hash(current: u64, next_word: u32) -> u64 {
    current.wrapping_mul(8_978_948_897_894_561_157)
        ^ ((1_u64 + u64::from(next_word)).wrapping_mul(17_894_857_484_156_487_943))
}

/// Whether no longer n-gram extends this one to the left. KenLM stores that in
/// the sign bit of the probability.
pub fn probing_independent_left(stored_prob_bits: u32) -> bool {
    (stored_prob_bits & 0x8000_0000) != 0
}

/// Decodes a log10 probability, whose sign bit KenLM uses otherwise.
pub fn decode_stored_prob_bits(stored_prob_bits: u32) -> f32 {
    f32::from_bits(stored_prob_bits | 0x8000_0000)
}
