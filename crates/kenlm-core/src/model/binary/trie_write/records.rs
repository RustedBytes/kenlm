use std::ops::Range;

use super::quant::QuantWriteTable;
use super::rows::Rows;
use crate::model::binary::layout::{
    array_bhiksha_count, array_bhiksha_inline_bits, array_bhiksha_size, required_bits,
};
use crate::model::binary::shared::{
    ARRAY_TRIE_VERSION, TRIE_LONGEST_VALUE_BITS, TRIE_MIDDLE_VALUE_BITS, TRIE_UNIGRAM_ENTRY_SIZE,
};
use crate::model::binary::types::BinaryMetadata;
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::bitpack_set;

/// How a record stores its scores.
pub(super) enum Values {
    /// 31-bit probability (the sign is implied) followed by a 32-bit backoff.
    Plain,
    /// Backoff table index followed by probability table index.
    Quantized {
        probs: QuantWriteTable,
        prob_bits: usize,
        /// The longest order has none.
        backoffs: Option<QuantWriteTable>,
        backoff_bits: usize,
    },
}

/// The records of one order. A word and its values are followed by a pointer
/// to the first child, except in the longest order.
pub(super) struct RecordFormat {
    /// Offset of the first record.
    offset: usize,
    word_bits: usize,
    values: Values,
    /// Position of the pointer in a record.
    next_offset: usize,
    next_bits: usize,
}

impl RecordFormat {
    /// `offset` is that of the table, which may start with an array of pointers.
    pub(super) fn new(
        metadata: &BinaryMetadata,
        level: usize,
        offset: usize,
        values: Values,
    ) -> Self {
        let word_bits = usize::from(required_bits(metadata.counts[0]));
        let is_longest = level == metadata.order;
        let value_bits = match &values {
            Values::Plain if is_longest => TRIE_LONGEST_VALUE_BITS,
            Values::Plain => TRIE_MIDDLE_VALUE_BITS,
            Values::Quantized { prob_bits, .. } if is_longest => *prob_bits,
            Values::Quantized {
                prob_bits,
                backoff_bits,
                ..
            } => prob_bits + backoff_bits,
        };
        let (array_size, next_bits) = match (metadata.counts.get(level), metadata.array_bits) {
            (None, _) => (0, 0),
            (Some(children), None) => (0, required_bits(*children)),
            (Some(children), Some(bits)) => {
                let entries = metadata.counts[level - 1] + 1;
                (
                    array_bhiksha_size(entries, *children, bits as u8),
                    array_bhiksha_inline_bits(entries, *children, bits as u8),
                )
            }
        };
        Self {
            offset: offset + array_size,
            word_bits,
            values,
            next_offset: word_bits + value_bits,
            next_bits: usize::from(next_bits),
        }
    }

    pub(super) fn write(&self, bytes: &mut [u8], index: usize, rows: &Rows) {
        let table = &mut bytes[self.offset..];
        let base = index * (self.next_offset + self.next_bits);
        bitpack_set(table, base, self.word_bits, u64::from(rows.word(index)));
        let position = base + self.word_bits;
        let prob = rows.prob(index);
        match &self.values {
            Values::Plain => {
                bitpack_set(table, position, 31, u64::from(prob.to_bits() & 0x7fff_ffff));
                if self.next_offset > self.word_bits + 31 {
                    let backoff = u64::from(rows.backoff(index).to_bits());
                    bitpack_set(table, position + 31, 32, backoff);
                }
            }
            Values::Quantized {
                probs,
                prob_bits,
                backoffs,
                backoff_bits,
            } => {
                let mut position = position;
                if let Some(backoffs) = backoffs {
                    let backoff = backoffs.encode(rows.backoff(index));
                    bitpack_set(table, position, *backoff_bits, backoff);
                    position += backoff_bits;
                }
                bitpack_set(table, position, *prob_bits, probs.encode(prob));
            }
        }
    }
}

/// Where the nodes of one order have the index of their first child.
pub(super) enum ChildPointers {
    Unigrams {
        offset: usize,
    },
    Records {
        /// Offset of the first record, and the position of the pointer in it.
        offset: usize,
        next_offset: usize,
        next_bits: usize,
        array: Option<PointerArray>,
    },
}

/// The high bits of pointers, stored as the first node for each value of them.
pub(super) struct PointerArray {
    range: Range<usize>,
    /// The next value without a node.
    next: usize,
}

impl ChildPointers {
    pub(super) fn of_unigrams(offset: usize) -> Self {
        Self::Unigrams { offset }
    }

    pub(super) fn of_records(
        bytes: &mut [u8],
        metadata: &BinaryMetadata,
        level: usize,
        format: &RecordFormat,
    ) -> Result<Self> {
        let array = match metadata.array_bits {
            Some(bits) => {
                let bits = bits as u8;
                let entries = metadata.counts[level - 1] + 1;
                let children = metadata.counts[level];
                let start = format.offset - array_bhiksha_size(entries, children, bits);
                let count = array_bhiksha_count(entries, children, bits);
                bytes[start] = ARRAY_TRIE_VERSION;
                bytes[start + 1] = bits;
                Some(PointerArray {
                    range: start + 8..start + 8 + 8 * count,
                    next: 1,
                })
            }
            None => None,
        };
        Ok(Self::Records {
            offset: format.offset,
            next_offset: format.next_offset,
            next_bits: format.next_bits,
            array,
        })
    }

    /// Has to be called for all nodes in ascending order, and once more for the
    /// end of the last one.
    pub(super) fn set(&mut self, bytes: &mut [u8], index: usize, child: u64) {
        match self {
            Self::Unigrams { offset } => {
                let start = *offset + index * TRIE_UNIGRAM_ENTRY_SIZE + 8;
                bytes[start..start + 8].copy_from_slice(&child.to_le_bytes());
            }
            Self::Records {
                offset,
                next_offset,
                next_bits,
                array,
            } => {
                let position = index * (*next_offset + *next_bits) + *next_offset;
                bitpack_set(&mut bytes[*offset..], position, *next_bits, child);
                if let Some(array) = array {
                    let (firsts, _) = bytes[array.range.clone()].as_chunks_mut::<8>();
                    let high = (child >> *next_bits) as usize;
                    while array.next <= high && array.next < firsts.len() {
                        firsts[array.next] = (index as u64).to_le_bytes();
                        array.next += 1;
                    }
                }
            }
        }
    }

    /// Checks that all pointers have been set.
    pub(super) fn finish(&self) -> Result<()> {
        match self {
            Self::Records {
                array: Some(array), ..
            } if array.next != array.range.len() / 8 => Err(KenlmError::InvalidBinaryHeader),
            _ => Ok(()),
        }
    }
}
