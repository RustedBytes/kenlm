use crate::model::binary::shared::{
    PROBING_LONGEST_ENTRY_SIZE, QUANT_TRIE_VERSION, TRIE_LONGEST_VALUE_BITS,
    TRIE_MIDDLE_VALUE_BITS, TRIE_UNIGRAM_ENTRY_SIZE, probing_buckets, probing_middle_entry_size,
    probing_weights_size,
};
use crate::model::binary::types::{BinaryMetadata, ModelType, TrieBinaryLayout, TrieQuantConfig};
use crate::model::error::{KenlmError, Result};

pub(crate) fn probing_search_layout(
    metadata: &BinaryMetadata,
    search_offset: usize,
) -> Result<ProbingSearchLayoutParts> {
    let weights_size = probing_weights_size(metadata.model_type)?;
    let middle_entry_size = probing_middle_entry_size(metadata.model_type)?;
    let unigram_size = table_size(metadata.counts[0], 1, weights_size)?;
    let mut cursor = advance(search_offset, unigram_size)?;
    let mut middle = Vec::new();
    if metadata.order > 2 {
        for order_idx in 1..metadata.order - 1 {
            let buckets = probing_buckets(metadata.counts[order_idx], metadata.probing_multiplier)?;
            let size = table_size(buckets, 0, middle_entry_size)?;
            middle.push((cursor, size));
            cursor = advance(cursor, size)?;
        }
    }
    let longest = if metadata.order >= 2 {
        let count = metadata.counts[metadata.order - 1];
        let buckets = probing_buckets(count, metadata.probing_multiplier)?;
        let size = table_size(buckets, 0, PROBING_LONGEST_ENTRY_SIZE)?;
        let offset = cursor;
        cursor = advance(cursor, size)?;
        Some((offset, size))
    } else {
        None
    };
    Ok((cursor - search_offset, unigram_size, middle, longest))
}

/// Size of `entries + extra` table entries. Counts come from the file, so all
/// layout arithmetic is checked.
pub(crate) fn table_size(entries: u64, extra: u64, entry_size: usize) -> Result<usize> {
    entries
        .checked_add(extra)
        .and_then(|entries| entries.checked_mul(entry_size as u64))
        .and_then(|size| usize::try_from(size).ok())
        .ok_or(KenlmError::InvalidBinaryHeader)
}

pub(crate) fn advance(offset: usize, size: usize) -> Result<usize> {
    offset
        .checked_add(size)
        .ok_or(KenlmError::InvalidBinaryHeader)
}

pub(crate) fn sorted_vocab_size(entries: u64) -> Result<usize> {
    table_size(entries, 1, size_of::<u64>())
}

pub(crate) fn trie_search_layout(
    metadata: &BinaryMetadata,
    search_offset: usize,
) -> Result<TrieSearchLayoutParts> {
    if !matches!(
        metadata.model_type,
        ModelType::Trie | ModelType::QuantTrie | ModelType::ArrayTrie | ModelType::QuantArrayTrie
    ) {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "plain trie layout does not apply to {:?}",
            metadata.model_type
        )));
    }
    let quant_size = trie_quant_size(metadata)?;
    let middle_value_bits = trie_middle_value_bits(metadata)?;
    let longest_value_bits = trie_longest_value_bits(metadata)?;
    let unigram_size = table_size(metadata.counts[0], 2, TRIE_UNIGRAM_ENTRY_SIZE)?;
    let mut cursor = advance(advance(search_offset, quant_size)?, unigram_size)?;
    let mut middle = Vec::new();
    if metadata.order > 2 {
        for order_idx in 1..metadata.order - 1 {
            let size = trie_bitpacked_size(
                metadata.counts[order_idx],
                metadata.counts[0],
                middle_value_bits + trie_middle_inline_bits(metadata, order_idx)?,
            )?;
            let bhiksha_size = trie_middle_bhiksha_size(metadata, order_idx)?;
            let size = advance(bhiksha_size, size)?;
            middle.push((cursor, size));
            cursor = advance(cursor, size)?;
        }
    }
    let longest = if metadata.order >= 2 {
        let size = trie_bitpacked_size(
            metadata.counts[metadata.order - 1],
            metadata.counts[0],
            longest_value_bits,
        )?;
        let offset = cursor;
        cursor = advance(cursor, size)?;
        Some((offset, size))
    } else {
        None
    };
    Ok((cursor - search_offset, unigram_size, middle, longest))
}

pub(crate) fn trie_middle_bhiksha_offsets(
    metadata: &BinaryMetadata,
    middle_offsets: &[(usize, usize)],
) -> Result<Vec<Option<(usize, usize)>>> {
    if !trie_uses_array_bhiksha(metadata.model_type) {
        return Ok(vec![None; middle_offsets.len()]);
    }
    let mut offsets = Vec::with_capacity(middle_offsets.len());
    for (idx, (offset, _)) in middle_offsets.iter().copied().enumerate() {
        let size = trie_middle_bhiksha_size(metadata, idx + 1)?;
        offsets.push(Some((offset, size)));
    }
    Ok(offsets)
}

fn trie_uses_array_bhiksha(model_type: ModelType) -> bool {
    matches!(model_type, ModelType::ArrayTrie | ModelType::QuantArrayTrie)
}

fn trie_middle_inline_bits(metadata: &BinaryMetadata, order_idx: usize) -> Result<usize> {
    if !trie_uses_array_bhiksha(metadata.model_type) {
        return Ok(required_bits(metadata.counts[order_idx + 1]) as usize);
    }
    let pointer_bits = metadata.array_bits.ok_or(KenlmError::InvalidBinaryHeader)? as u8;
    Ok(array_bhiksha_inline_bits(
        metadata.counts[order_idx] + 1,
        metadata.counts[order_idx + 1],
        pointer_bits,
    ) as usize)
}

fn trie_middle_bhiksha_size(metadata: &BinaryMetadata, order_idx: usize) -> Result<usize> {
    if !trie_uses_array_bhiksha(metadata.model_type) {
        return Ok(0);
    }
    let pointer_bits = metadata.array_bits.ok_or(KenlmError::InvalidBinaryHeader)? as u8;
    Ok(array_bhiksha_size(
        metadata.counts[order_idx] + 1,
        metadata.counts[order_idx + 1],
        pointer_bits,
    ))
}

pub(crate) fn array_bhiksha_size(max_offset: u64, max_next: u64, pointer_bits: u8) -> usize {
    8 * (1 + array_bhiksha_count(max_offset, max_next, pointer_bits)) + 7
}

pub(crate) fn array_bhiksha_count(max_offset: u64, max_next: u64, pointer_bits: u8) -> usize {
    let inline_bits = array_bhiksha_inline_bits(max_offset, max_next, pointer_bits);
    ((max_next >> inline_bits) + 1) as usize
}

pub(crate) fn array_bhiksha_inline_bits(max_offset: u64, max_next: u64, pointer_bits: u8) -> u8 {
    let required = required_bits(max_next);
    let chop = array_bhiksha_chop_bits(max_offset, max_next, pointer_bits);
    required - chop
}

fn array_bhiksha_chop_bits(max_offset: u64, max_next: u64, pointer_bits: u8) -> u8 {
    let required = required_bits(max_next);
    let mut best_chop = 0_u8;
    let mut lowest = i64::MAX;
    for chop in 0..=required.min(pointer_bits) {
        let change =
            ((max_next >> (required - chop)) as i64) * 64 - (max_offset as i64) * i64::from(chop);
        if change < lowest {
            lowest = change;
            best_chop = chop;
        }
    }
    best_chop
}

pub(crate) fn trie_quant_size(metadata: &BinaryMetadata) -> Result<usize> {
    if !matches!(
        metadata.model_type,
        ModelType::QuantTrie | ModelType::QuantArrayTrie
    ) {
        return Ok(0);
    }
    let (prob_bits, backoff_bits) = metadata.quant_bits.ok_or(KenlmError::InvalidBinaryHeader)?;
    Ok(8 + (metadata.order.saturating_sub(2))
        * (((1usize) << prob_bits) + ((1usize) << backoff_bits))
        * size_of::<f32>()
        + ((1usize) << prob_bits) * size_of::<f32>())
}

fn trie_middle_value_bits(metadata: &BinaryMetadata) -> Result<usize> {
    match metadata.model_type {
        ModelType::Trie | ModelType::ArrayTrie => Ok(TRIE_MIDDLE_VALUE_BITS),
        ModelType::QuantTrie | ModelType::QuantArrayTrie => {
            let (prob_bits, backoff_bits) =
                metadata.quant_bits.ok_or(KenlmError::InvalidBinaryHeader)?;
            Ok(prob_bits + backoff_bits)
        }
        other => Err(KenlmError::UnsupportedBinaryLayout(format!(
            "trie value bits are not supported for {other:?}"
        ))),
    }
}

fn trie_longest_value_bits(metadata: &BinaryMetadata) -> Result<usize> {
    match metadata.model_type {
        ModelType::Trie | ModelType::ArrayTrie => Ok(TRIE_LONGEST_VALUE_BITS),
        ModelType::QuantTrie | ModelType::QuantArrayTrie => metadata
            .quant_bits
            .map(|(prob_bits, _)| prob_bits)
            .ok_or(KenlmError::InvalidBinaryHeader),
        other => Err(KenlmError::UnsupportedBinaryLayout(format!(
            "trie value bits are not supported for {other:?}"
        ))),
    }
}

pub(crate) fn trie_quant_config(
    bytes: &[u8],
    layout: &TrieBinaryLayout,
) -> Result<Option<TrieQuantConfig>> {
    let Some(offset) = layout.quant_offset else {
        return Ok(None);
    };
    let header = bytes
        .get(offset..offset + 3)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    if header[0] != QUANT_TRIE_VERSION || header[1] == 0 || header[2] == 0 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(Some(TrieQuantConfig {
        prob_bits: header[1],
        backoff_bits: header[2],
    }))
}

fn trie_bitpacked_size(entries: u64, max_vocab: u64, remaining_bits: usize) -> Result<usize> {
    let total_bits = required_bits(max_vocab) as usize + remaining_bits;
    if total_bits == 0 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    // Bit offsets must fit into usize as well.
    let bits = table_size(entries, 1, total_bits)?;
    advance(bits.div_ceil(8), size_of::<u64>())
}

pub(crate) fn required_bits(mut max_value: u64) -> u8 {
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

/// Checks that a file ends with `count` vocabulary strings. Scoring only needs
/// the hashed vocabulary, so the strings are not stored.
pub(crate) fn check_vocab_strings(bytes: &[u8], count: usize) -> Result<()> {
    let terminators = bytes.iter().filter(|byte| **byte == 0).count();
    if bytes.starts_with(b"<unk>\0") && bytes.ends_with(b"\0") && terminators >= count {
        Ok(())
    } else {
        Err(KenlmError::InvalidBinaryHeader)
    }
}

pub(crate) type ProbingSearchLayoutParts =
    (usize, usize, Vec<(usize, usize)>, Option<(usize, usize)>);

pub(crate) type TrieSearchLayoutParts = (usize, usize, Vec<(usize, usize)>, Option<(usize, usize)>);
