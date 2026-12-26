use super::plan::{TrieWriteNode, TrieWritePlan, TrieWriteVocab};
use super::quant::{QuantWritePlan, QuantWriteTable};
use crate::model::binary::layout::{
    array_bhiksha_count, array_bhiksha_inline_bits, array_bhiksha_size, required_bits,
};
use crate::model::binary::shared::{
    ARRAY_TRIE_VERSION, TRIE_LONGEST_VALUE_BITS, TRIE_MIDDLE_VALUE_BITS, TRIE_UNIGRAM_ENTRY_SIZE,
};
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::bitpack_set;

/// How a middle-order record stores its probability and backoff.
enum MiddleValues<'a> {
    /// 31-bit probability (the sign is implied) followed by a 32-bit backoff.
    Plain,
    /// Backoff table index followed by probability table index.
    Quantized {
        probs: &'a QuantWriteTable,
        backoffs: &'a QuantWriteTable,
        prob_bits: usize,
        backoff_bits: usize,
    },
}

impl<'a> MiddleValues<'a> {
    fn new(quant: Option<&'a QuantWritePlan>, level: usize) -> Result<Self> {
        let Some(quant) = quant else {
            return Ok(Self::Plain);
        };
        Ok(Self::Quantized {
            probs: quant
                .middle_probs
                .get(level - 2)
                .ok_or(KenlmError::InvalidBinaryHeader)?,
            backoffs: quant
                .middle_backoffs
                .get(level - 2)
                .ok_or(KenlmError::InvalidBinaryHeader)?,
            prob_bits: quant.prob_bits as usize,
            backoff_bits: quant.backoff_bits as usize,
        })
    }

    fn bits(&self) -> usize {
        match self {
            Self::Plain => TRIE_MIDDLE_VALUE_BITS,
            Self::Quantized {
                prob_bits,
                backoff_bits,
                ..
            } => prob_bits + backoff_bits,
        }
    }

    fn write(&self, table: &mut [u8], bit_offset: usize, node: &TrieWriteNode) {
        match self {
            Self::Plain => {
                write_trie_prob31_bits(table, bit_offset, node.prob);
                bitpack_set(
                    table,
                    bit_offset + 31,
                    32,
                    u64::from(node.backoff.to_bits()),
                );
            }
            Self::Quantized {
                probs,
                backoffs,
                prob_bits,
                backoff_bits,
            } => {
                bitpack_set(
                    table,
                    bit_offset,
                    *backoff_bits,
                    backoffs.encode(node.backoff),
                );
                bitpack_set(
                    table,
                    bit_offset + backoff_bits,
                    *prob_bits,
                    probs.encode(node.prob),
                );
            }
        }
    }
}

pub(super) fn write_sorted_trie_vocab(bytes: &mut Vec<u8>, vocab: &TrieWriteVocab) {
    write_vec_u64(bytes, vocab.sorted_hashes.len() as u64);
    for hash in &vocab.sorted_hashes {
        write_vec_u64(bytes, *hash);
    }
    for _ in vocab.sorted_hashes.len()..vocab.words_by_id.len() {
        write_vec_u64(bytes, 0);
    }
}

pub(super) fn write_trie_vocab_strings(bytes: &mut Vec<u8>, vocab: &TrieWriteVocab) {
    for word in &vocab.words_by_id {
        bytes.extend_from_slice(word.as_bytes());
        bytes.push(0);
    }
}

fn write_vec_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

pub(super) fn write_trie_unigrams(table: &mut [u8], plan: &TrieWritePlan) -> Result<()> {
    let starts = plan
        .child_starts
        .get(1)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    for (id, weights) in plan.unigrams.iter().enumerate() {
        let offset = id * TRIE_UNIGRAM_ENTRY_SIZE;
        table[offset..offset + 4].copy_from_slice(&weights.prob.to_le_bytes());
        table[offset + 4..offset + 8].copy_from_slice(&weights.backoff.to_le_bytes());
        table[offset + 8..offset + 16].copy_from_slice(&starts[id].to_le_bytes());
    }
    let sentinel_offset = plan.unigrams.len() * TRIE_UNIGRAM_ENTRY_SIZE;
    table[sentinel_offset + 8..sentinel_offset + 16]
        .copy_from_slice(&starts[plan.unigrams.len()].to_le_bytes());
    Ok(())
}

/// Writes one middle order. With `pointer_bits`, the high bits of the child
/// pointers move to a Bhiksha side table stored in front of the records.
pub(super) fn write_trie_middle(
    table: &mut [u8],
    plan: &TrieWritePlan,
    quant: Option<&QuantWritePlan>,
    level: usize,
    pointer_bits: Option<u8>,
) -> Result<()> {
    let nodes = &plan.levels[level];
    let starts = plan
        .child_starts
        .get(level)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    let values = MiddleValues::new(quant, level)?;

    let (payload, next_bits, next_mask) = match pointer_bits {
        None => (table, required_bits(plan.counts[level]) as usize, u64::MAX),
        Some(pointer_bits) => {
            let entries = plan.counts[level - 1] + 1;
            let max_next = plan.counts[level];
            let (side_table, payload) = table
                .split_at_mut_checked(array_bhiksha_size(entries, max_next, pointer_bits))
                .ok_or(KenlmError::InvalidBinaryHeader)?;
            write_array_bhiksha_side_table(side_table, plan, level, pointer_bits)?;
            let next_bits = array_bhiksha_inline_bits(entries, max_next, pointer_bits) as usize;
            let next_mask = if next_bits == 64 {
                u64::MAX
            } else {
                (1_u64 << next_bits) - 1
            };
            (payload, next_bits, next_mask)
        }
    };

    let word_bits = required_bits(plan.counts[0]) as usize;
    let next_offset = word_bits + values.bits();
    let total_bits = next_offset + next_bits;
    for (index, node) in nodes.iter().enumerate() {
        let base = index * total_bits;
        bitpack_set(
            payload,
            base,
            word_bits,
            u64::from(node.rev_words[level - 1]),
        );
        values.write(payload, base + word_bits, node);
        bitpack_set(
            payload,
            base + next_offset,
            next_bits,
            starts[index] & next_mask,
        );
    }
    // The extra record only holds the end pointer of the last node.
    bitpack_set(
        payload,
        nodes.len() * total_bits + next_offset,
        next_bits,
        starts[nodes.len()] & next_mask,
    );
    Ok(())
}

fn write_array_bhiksha_side_table(
    side_table: &mut [u8],
    plan: &TrieWritePlan,
    level: usize,
    pointer_bits: u8,
) -> Result<()> {
    let nodes = &plan.levels[level];
    let starts = plan
        .child_starts
        .get(level)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    let inline_bits =
        array_bhiksha_inline_bits(plan.counts[level - 1] + 1, plan.counts[level], pointer_bits);
    let count = array_bhiksha_count(plan.counts[level - 1] + 1, plan.counts[level], pointer_bits);
    if side_table.len() < 8 * (1 + count) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    side_table[0] = ARRAY_TRIE_VERSION;
    side_table[1] = pointer_bits;
    let mut buckets = vec![0_u64; count];
    let mut write_to = 1usize;
    for (index, value) in starts.iter().take(nodes.len() + 1).copied().enumerate() {
        let high = (value >> inline_bits) as usize;
        while write_to <= high && write_to < buckets.len() {
            buckets[write_to] = index as u64;
            write_to += 1;
        }
    }
    if write_to != buckets.len() {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    for (idx, value) in buckets.iter().enumerate() {
        let offset = 8 + idx * 8;
        side_table[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

pub(super) fn write_trie_longest(
    table: &mut [u8],
    plan: &TrieWritePlan,
    quant: Option<&QuantWritePlan>,
    level: usize,
) {
    let word_bits = required_bits(plan.counts[0]) as usize;
    let value_bits = quant.map_or(TRIE_LONGEST_VALUE_BITS, |quant| quant.prob_bits as usize);
    let total_bits = word_bits + value_bits;
    for (index, node) in plan.levels[level].iter().enumerate() {
        let base = index * total_bits;
        bitpack_set(table, base, word_bits, u64::from(node.rev_words[level - 1]));
        match quant {
            Some(quant) => bitpack_set(
                table,
                base + word_bits,
                value_bits,
                quant.longest_probs.encode(node.prob),
            ),
            None => write_trie_prob31_bits(table, base + word_bits, node.prob),
        }
    }
}

fn write_trie_prob31_bits(table: &mut [u8], bit_offset: usize, prob: f32) {
    bitpack_set(
        table,
        bit_offset,
        31,
        u64::from(prob.to_bits() & 0x7fff_ffff),
    );
}
