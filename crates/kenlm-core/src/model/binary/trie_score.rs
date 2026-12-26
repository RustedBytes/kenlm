use crate::model::binary::layout::{array_bhiksha_inline_bits, array_bhiksha_size, required_bits};
use crate::model::binary::shared::{
    TRIE_LONGEST_VALUE_BITS, TRIE_MIDDLE_VALUE_BITS, TRIE_UNIGRAM_ENTRY_SIZE, read_f32, read_u64,
};
use crate::model::binary::types::{ProbingProbBackoff, TrieBinary, TrieNodeRange};
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::{bitpack_get, murmur_hash64a};

pub(crate) fn trie_bytes(trie: &TrieBinary, offset: usize, size: usize) -> Result<&[u8]> {
    trie.bytes
        .get(offset..offset + size)
        .ok_or(KenlmError::InvalidBinaryHeader)
}

pub(crate) fn sorted_vocab_lookup(vocab_bytes: &[u8], word: &str) -> Result<u32> {
    if word == "<unk>" {
        return Ok(0);
    }
    let entries = read_u64(vocab_bytes, 0).ok_or(KenlmError::InvalidBinaryHeader)? as usize;
    if vocab_bytes.len() / 8 <= entries {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let key = murmur_hash64a(word.as_bytes(), 0);
    let mut low = 0usize;
    let mut high = entries;
    while low < high {
        let mid = low + (high - low) / 2;
        let value = read_u64(vocab_bytes, 8 + mid * 8).ok_or(KenlmError::InvalidBinaryHeader)?;
        match value.cmp(&key) {
            std::cmp::Ordering::Less => low = mid + 1,
            std::cmp::Ordering::Greater => high = mid,
            std::cmp::Ordering::Equal => return Ok((mid + 1) as u32),
        }
    }
    Ok(0)
}

fn trie_unigram_from_binary(
    trie: &TrieBinary,
    word: u32,
) -> Result<(ProbingProbBackoff, TrieNodeRange, bool)> {
    let offset = trie.layout.unigram_offset + word as usize * TRIE_UNIGRAM_ENTRY_SIZE;
    let next_offset = offset + TRIE_UNIGRAM_ENTRY_SIZE;
    let bytes = &trie.bytes;
    let weights = ProbingProbBackoff {
        prob: read_f32(bytes, offset).ok_or(KenlmError::InvalidBinaryHeader)?,
        backoff: read_f32(bytes, offset + 4).ok_or(KenlmError::InvalidBinaryHeader)?,
    };
    let node = TrieNodeRange {
        begin: read_u64(bytes, offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?,
        end: read_u64(bytes, next_offset + 8).ok_or(KenlmError::InvalidBinaryHeader)?,
    };
    Ok((weights, node, node.begin == node.end))
}

fn trie_middle_from_binary(
    trie: &TrieBinary,
    order: usize,
    word: u32,
    node: TrieNodeRange,
) -> Result<Option<(ProbingProbBackoff, TrieNodeRange, bool)>> {
    let Some((offset, size)) = trie.layout.middle_offsets.get(order - 2).copied() else {
        return Ok(None);
    };
    let table = trie_bytes(trie, offset, size)?;
    let word_bits = required_bits(trie.counts[0]) as usize;
    let bhiksha_size = trie_middle_bhiksha_size_for_binary(trie, order);
    if bhiksha_size > table.len() {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let payload = &table[bhiksha_size..];
    let next_bits = trie_middle_inline_bits_for_binary(trie, order);
    let value_bits = trie.quant.map_or(TRIE_MIDDLE_VALUE_BITS, |quant| {
        quant.prob_bits as usize + quant.backoff_bits as usize
    });
    let total_bits = word_bits + value_bits + next_bits;
    let Some(index) = trie_find_word(payload, node, word, word_bits, total_bits)? else {
        return Ok(None);
    };
    let base = index as usize * total_bits;
    let (prob, backoff) = trie_middle_value(trie, order, payload, base + word_bits)?;
    let next = if trie.array_bits.is_some() {
        trie_array_next(
            &table[..bhiksha_size],
            payload,
            index,
            base + word_bits + value_bits,
            total_bits,
            next_bits,
        )?
    } else {
        let next_begin = trie_read_bits(payload, base + word_bits + value_bits, next_bits)?;
        let next_end = trie_read_bits(
            payload,
            base + total_bits + word_bits + value_bits,
            next_bits,
        )?;
        TrieNodeRange {
            begin: next_begin,
            end: next_end,
        }
    };
    Ok(Some((
        ProbingProbBackoff { prob, backoff },
        next,
        next.begin == next.end,
    )))
}

fn trie_longest_from_binary(
    trie: &TrieBinary,
    word: u32,
    node: TrieNodeRange,
) -> Result<Option<f32>> {
    let Some((offset, size)) = trie.layout.longest_offset else {
        return Ok(None);
    };
    let table = trie_bytes(trie, offset, size)?;
    let word_bits = required_bits(trie.counts[0]) as usize;
    let value_bits = trie
        .quant
        .map_or(TRIE_LONGEST_VALUE_BITS, |quant| quant.prob_bits as usize);
    let total_bits = word_bits + value_bits;
    let Some(index) = trie_find_word(table, node, word, word_bits, total_bits)? else {
        return Ok(None);
    };
    trie_longest_value(trie, table, index as usize * total_bits + word_bits).map(Some)
}

fn trie_middle_inline_bits_for_binary(trie: &TrieBinary, order: usize) -> usize {
    let Some(pointer_bits) = trie.array_bits else {
        return required_bits(trie.counts[order]) as usize;
    };

    array_bhiksha_inline_bits(trie.counts[order - 1] + 1, trie.counts[order], pointer_bits) as usize
}

fn trie_middle_bhiksha_size_for_binary(trie: &TrieBinary, order: usize) -> usize {
    let Some(pointer_bits) = trie.array_bits else {
        return 0;
    };
    array_bhiksha_size(trie.counts[order - 1] + 1, trie.counts[order], pointer_bits)
}

fn trie_array_next(
    side_table: &[u8],
    payload: &[u8],
    index: u64,
    inline_bit_offset: usize,
    total_bits: usize,
    inline_bits: usize,
) -> Result<TrieNodeRange> {
    let begin_bucket = trie_array_bhiksha_bucket(side_table, index)?;
    let end_bucket = trie_array_bhiksha_bucket(side_table, index + 1)?;
    let inline_begin = trie_read_bits(payload, inline_bit_offset, inline_bits)?;
    let inline_end = trie_read_bits(payload, inline_bit_offset + total_bits, inline_bits)?;
    Ok(TrieNodeRange {
        begin: (begin_bucket << inline_bits) | inline_begin,
        end: (end_bucket << inline_bits) | inline_end,
    })
}

fn trie_array_bhiksha_bucket(side_table: &[u8], index: u64) -> Result<u64> {
    if side_table.len() < 23 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let offset_bytes = side_table.len() - 7;
    if offset_bytes < 16 || !offset_bytes.is_multiple_of(8) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let count = offset_bytes / 8 - 1;
    let mut low = 0usize;
    let mut high = count;
    while low < high {
        let mid = low + (high - low) / 2;
        let value = read_u64(side_table, 8 + mid * 8).ok_or(KenlmError::InvalidBinaryHeader)?;
        if value <= index {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    if low == 0 {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok((low - 1) as u64)
}

fn trie_middle_value(
    trie: &TrieBinary,
    order: usize,
    table: &[u8],
    bit_offset: usize,
) -> Result<(f32, f32)> {
    let Some(quant) = trie.quant else {
        let prob = trie_read_non_positive_float31(table, bit_offset)?;
        let backoff_bits = trie_read_bits(table, bit_offset + 31, 32)? as u32;
        return Ok((prob, f32::from_bits(backoff_bits)));
    };
    let backoff_index = trie_read_bits(table, bit_offset, quant.backoff_bits as usize)? as usize;
    let prob_index = trie_read_bits(
        table,
        bit_offset + quant.backoff_bits as usize,
        quant.prob_bits as usize,
    )? as usize;
    Ok((
        trie_quant_prob(trie, order, prob_index)?,
        trie_quant_backoff(trie, order, backoff_index)?,
    ))
}

fn trie_longest_value(trie: &TrieBinary, table: &[u8], bit_offset: usize) -> Result<f32> {
    let Some(quant) = trie.quant else {
        return trie_read_non_positive_float31(table, bit_offset);
    };
    let prob_index = trie_read_bits(table, bit_offset, quant.prob_bits as usize)? as usize;
    trie_quant_longest_prob(trie, prob_index)
}

fn trie_quant_prob(trie: &TrieBinary, order: usize, index: usize) -> Result<f32> {
    let (prob_offset, _) = trie_quant_middle_table_offsets(trie, order)?;
    trie_quant_table_value(trie, prob_offset, index)
}

fn trie_quant_backoff(trie: &TrieBinary, order: usize, index: usize) -> Result<f32> {
    let (_, backoff_offset) = trie_quant_middle_table_offsets(trie, order)?;
    trie_quant_table_value(trie, backoff_offset, index)
}

fn trie_quant_longest_prob(trie: &TrieBinary, index: usize) -> Result<f32> {
    let quant = trie.quant.ok_or(KenlmError::InvalidBinaryHeader)?;
    let offset = trie_quant_base(trie)?
        + 8
        + trie.counts.len().saturating_sub(2)
            * (((1usize) << quant.prob_bits) + ((1usize) << quant.backoff_bits))
            * size_of::<f32>();
    trie_quant_table_value(trie, offset, index)
}

fn trie_quant_middle_table_offsets(trie: &TrieBinary, order: usize) -> Result<(usize, usize)> {
    let quant = trie.quant.ok_or(KenlmError::InvalidBinaryHeader)?;
    if order < 2 || order >= trie.counts.len() {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let prob_table = ((1usize) << quant.prob_bits) * size_of::<f32>();
    let backoff_table = ((1usize) << quant.backoff_bits) * size_of::<f32>();
    let middle_table = prob_table + backoff_table;
    let prob_offset = trie_quant_base(trie)? + 8 + (order - 2) * middle_table;
    Ok((prob_offset, prob_offset + prob_table))
}

fn trie_quant_table_value(trie: &TrieBinary, table_offset: usize, index: usize) -> Result<f32> {
    read_f32(&trie.bytes, table_offset + index * size_of::<f32>())
        .ok_or(KenlmError::InvalidBinaryHeader)
}

fn trie_quant_base(trie: &TrieBinary) -> Result<usize> {
    trie.layout
        .quant_offset
        .ok_or(KenlmError::InvalidBinaryHeader)
}

/// Positions come from the file, so the product may overflow.
fn bit_position(index: u64, total_bits: usize) -> Result<usize> {
    usize::try_from(index)
        .ok()
        .and_then(|index| index.checked_mul(total_bits))
        .ok_or(KenlmError::InvalidBinaryHeader)
}

fn trie_find_word(
    table: &[u8],
    node: TrieNodeRange,
    word: u32,
    word_bits: usize,
    total_bits: usize,
) -> Result<Option<u64>> {
    let mut low = node.begin;
    let mut high = node.end;
    while low < high {
        let mid = low + (high - low) / 2;
        let mid_word = trie_read_bits(table, bit_position(mid, total_bits)?, word_bits)? as u32;
        match mid_word.cmp(&word) {
            std::cmp::Ordering::Less => low = mid + 1,
            std::cmp::Ordering::Greater => high = mid,
            std::cmp::Ordering::Equal => return Ok(Some(mid)),
        }
    }
    Ok(None)
}

/// Scores `word` without the backoff of its context.
///
/// `backoffs` receives the backoffs of all matched n-grams by order. They are
/// what scoring the following word needs.
pub(crate) fn trie_score_except_backoff(
    trie: &TrieBinary,
    order: usize,
    context_rbegin: &[u32],
    word: u32,
    backoffs: &mut Vec<f32>,
) -> Result<(f32, usize)> {
    let (unigram, mut node, mut independent_left) = trie_unigram_from_binary(trie, word)?;
    backoffs.clear();
    backoffs.push(unigram.backoff);
    let mut prob = unigram.prob;
    let mut matched = 1usize;

    for (idx, context_word) in context_rbegin.iter().enumerate() {
        if independent_left {
            break;
        }
        let candidate_order = idx + 2;
        if candidate_order == order {
            if let Some(longest_prob) = trie_longest_from_binary(trie, *context_word, node)? {
                prob = longest_prob;
                matched = candidate_order;
            }
            break;
        }
        let Some((middle, next, next_independent_left)) =
            trie_middle_from_binary(trie, candidate_order, *context_word, node)?
        else {
            break;
        };
        prob = middle.prob;
        backoffs.push(middle.backoff);
        matched = candidate_order;
        independent_left = next_independent_left;
        node = next;
    }

    Ok((prob, matched))
}

fn trie_read_non_positive_float31(table: &[u8], bit_offset: usize) -> Result<f32> {
    let bits = trie_read_bits(table, bit_offset, 31)? as u32;
    Ok(f32::from_bits(bits | 0x8000_0000))
}

fn trie_read_bits(table: &[u8], bit_offset: usize, bit_width: usize) -> Result<u64> {
    if bit_width == 0 {
        return Ok(0);
    }
    let end = bit_offset.checked_add(bit_width);
    if bit_width > 64 || end.is_none_or(|end| end.div_ceil(8) > table.len()) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(bitpack_get(table, bit_offset, bit_width))
}
