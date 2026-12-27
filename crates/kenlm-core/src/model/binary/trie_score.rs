use std::cmp::Ordering;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::layout::{
    advance, array_bhiksha_inline_bits, array_bhiksha_size, required_bits, trie_quant_config,
};
use crate::model::binary::shared::{
    TRIE_LONGEST_VALUE_BITS, TRIE_MIDDLE_VALUE_BITS, TRIE_UNIGRAM_ENTRY_SIZE, read_f32, read_u64,
};
use crate::model::binary::types::{
    BinaryMetadata, TrieBinary, TrieBinaryLayout, TrieNodeRange, TrieTable, TrieValues,
};
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::{bitpack_try_get, murmur_hash64a};
use crate::model::vocabulary::Vocabulary;

impl TrieBinary {
    /// Works out the format of all records, which is the same for every lookup.
    pub(crate) fn new(
        bytes: ModelBytes,
        layout: &TrieBinaryLayout,
        metadata: &BinaryMetadata,
    ) -> Result<Self> {
        let counts = &metadata.counts;
        let quant = trie_quant_config(&bytes, layout)?;
        let word_bits = usize::from(required_bits(counts[0]));
        // Every middle order has a table of probabilities and one of backoffs.
        let mut quant_offset = layout.quant_offset.unwrap_or_default() + 8;

        let mut middle = Vec::with_capacity(layout.middle_offsets.len());
        for ((offset, size), counts) in layout.middle_offsets.iter().zip(counts[1..].windows(2)) {
            let end = advance(*offset, *size)?;
            let (entries, max_next) = (counts[0] + 1, counts[1]);
            let (pointers_size, next_bits) = match metadata.array_bits {
                Some(bits) => (
                    array_bhiksha_size(entries, max_next, bits as u8),
                    array_bhiksha_inline_bits(entries, max_next, bits as u8),
                ),
                None => (0, required_bits(max_next)),
            };
            if pointers_size > *size {
                return Err(KenlmError::InvalidBinaryHeader);
            }
            let records = offset + pointers_size;
            let (values, value_bits) = match quant {
                Some(quant) => {
                    let probs = quant_offset;
                    let backoffs = probs + (size_of::<f32>() << quant.prob_bits);
                    quant_offset = backoffs + (size_of::<f32>() << quant.backoff_bits);
                    let (prob_bits, backoff_bits) = (
                        usize::from(quant.prob_bits),
                        usize::from(quant.backoff_bits),
                    );
                    let values = TrieValues::Quantized {
                        prob_bits,
                        probs,
                        backoff_bits,
                        backoffs,
                    };
                    (values, prob_bits + backoff_bits)
                }
                None => (TrieValues::Plain, TRIE_MIDDLE_VALUE_BITS),
            };
            let next_bits = usize::from(next_bits);
            middle.push(TrieTable {
                pointers: metadata.array_bits.map(|_| *offset..records),
                records: records..end,
                word_bits,
                values,
                next_bits,
                record_bits: word_bits + value_bits + next_bits,
            });
        }

        let longest = match layout.longest_offset {
            Some((offset, size)) => {
                let (values, value_bits) = match quant {
                    Some(quant) => {
                        let prob_bits = usize::from(quant.prob_bits);
                        let values = TrieValues::Quantized {
                            prob_bits,
                            probs: quant_offset,
                            backoff_bits: 0,
                            backoffs: 0,
                        };
                        (values, prob_bits)
                    }
                    None => (TrieValues::Plain, TRIE_LONGEST_VALUE_BITS),
                };
                Some(TrieTable {
                    pointers: None,
                    records: offset..advance(offset, size)?,
                    word_bits,
                    values,
                    next_bits: 0,
                    record_bits: word_bits + value_bits,
                })
            }
            None => None,
        };
        Ok(Self {
            unigrams: layout.unigram_offset,
            max_word: u32::try_from(counts[0]).unwrap_or(u32::MAX),
            middle,
            longest,
            strings: metadata
                .has_vocabulary
                .then_some(layout.vocab_string_offset),
            bytes,
        })
    }

    fn slice(&self, range: &std::ops::Range<usize>) -> Result<&[u8]> {
        self.bytes
            .get(range.clone())
            .ok_or(KenlmError::InvalidBinaryHeader)
    }

    fn unigram(&self, word: u32) -> Option<(f32, f32, TrieNodeRange)> {
        let offset = self.unigrams + word as usize * TRIE_UNIGRAM_ENTRY_SIZE;
        let node = TrieNodeRange {
            begin: read_u64(&self.bytes, offset + 8)?,
            end: read_u64(&self.bytes, offset + TRIE_UNIGRAM_ENTRY_SIZE + 8)?,
        };
        Some((
            read_f32(&self.bytes, offset)?,
            read_f32(&self.bytes, offset + 4)?,
            node,
        ))
    }

    /// Finds a child of `node`, and returns its values and its own children.
    fn middle(
        &self,
        table: &TrieTable,
        word: u32,
        node: TrieNodeRange,
    ) -> Result<Option<(f32, f32, TrieNodeRange)>> {
        let records = self.slice(&table.records)?;
        let Some((index, position)) = find_word(records, table, word, node, self.max_word)? else {
            return Ok(None);
        };
        self.middle_values(table, records, index, position)
            .map(Some)
    }

    /// Reads the probability, backoff and children of the record at `index`,
    /// which starts at bit `position` of `records`.
    fn middle_values(
        &self,
        table: &TrieTable,
        records: &[u8],
        index: u64,
        position: usize,
    ) -> Result<(f32, f32, TrieNodeRange)> {
        let values = position + table.word_bits;
        let (prob, backoff, next) = match table.values {
            TrieValues::Plain => (
                read_non_positive_float31(records, values)?,
                f32::from_bits(read_bits(records, values + 31, 32)? as u32),
                values + TRIE_MIDDLE_VALUE_BITS,
            ),
            TrieValues::Quantized {
                prob_bits,
                probs,
                backoff_bits,
                backoffs,
            } => {
                let backoff = read_bits(records, values, backoff_bits)?;
                let prob = read_bits(records, values + backoff_bits, prob_bits)?;
                (
                    self.quantized(probs, prob)?,
                    self.quantized(backoffs, backoff)?,
                    values + backoff_bits + prob_bits,
                )
            }
        };
        let mut children = TrieNodeRange {
            begin: read_bits(records, next, table.next_bits)?,
            end: read_bits(records, next + table.record_bits, table.next_bits)?,
        };
        if let Some(pointers) = &table.pointers {
            let (begin, end) = high_pointer_bits(self.slice(pointers)?, index)
                .ok_or(KenlmError::InvalidBinaryHeader)?;
            children.begin |= begin << table.next_bits;
            children.end |= end << table.next_bits;
        }
        Ok((prob, backoff, children))
    }

    fn longest(&self, word: u32, node: TrieNodeRange) -> Result<Option<f32>> {
        let Some(table) = &self.longest else {
            return Ok(None);
        };
        let records = self.slice(&table.records)?;
        let Some((_, position)) = find_word(records, table, word, node, self.max_word)? else {
            return Ok(None);
        };
        self.longest_prob(table, records, position).map(Some)
    }

    fn longest_prob(&self, table: &TrieTable, records: &[u8], position: usize) -> Result<f32> {
        let values = position + table.word_bits;
        match table.values {
            TrieValues::Plain => read_non_positive_float31(records, values),
            TrieValues::Quantized {
                prob_bits, probs, ..
            } => self.quantized(probs, read_bits(records, values, prob_bits)?),
        }
    }

    /// The words of the vocabulary strings by id, which `vocab` gives.
    ///
    /// # Errors
    ///
    /// Fails if the file has no vocabulary strings or they do not match the
    /// vocabulary.
    pub(crate) fn words(&self, vocab: &Vocabulary) -> Result<Vec<String>> {
        let offset = self.strings.ok_or(KenlmError::MissingBinaryVocabulary)?;
        let strings = self
            .bytes
            .get(offset..)
            .ok_or(KenlmError::InvalidBinaryHeader)?;
        let mut words = vec![None; self.max_word as usize];
        for string in strings.split(|byte| *byte == 0).take(words.len()) {
            let word = std::str::from_utf8(string).map_err(|_| KenlmError::InvalidBinaryHeader)?;
            let slot = vocab
                .index(word)
                .and_then(|id| words.get_mut(id as usize))
                .ok_or(KenlmError::InvalidBinaryHeader)?;
            *slot = Some(word.to_owned());
        }
        words
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(KenlmError::InvalidBinaryHeader)
    }

    /// Calls `visit` with every n-gram of the trie, as word ids from the last
    /// word back to the first, with its probability and, below the highest
    /// order, its backoff. Children follow their parent.
    pub(crate) fn walk(
        &self,
        mut visit: impl FnMut(&[u32], f32, Option<f32>) -> Result<()>,
    ) -> Result<()> {
        let mut context = Vec::with_capacity(self.middle.len() + 2);
        for word in 0..self.max_word {
            let (prob, backoff, children) =
                self.unigram(word).ok_or(KenlmError::InvalidBinaryHeader)?;
            context.push(word);
            visit(&context, prob, self.longest.is_some().then_some(backoff))?;
            self.walk_children(0, children, &mut context, &mut visit)?;
            context.pop();
        }
        Ok(())
    }

    /// Visits the children of the n-gram `context`, which are in the middle
    /// table `level`, or in the longest table after the middle ones.
    fn walk_children(
        &self,
        level: usize,
        node: TrieNodeRange,
        context: &mut Vec<u32>,
        visit: &mut impl FnMut(&[u32], f32, Option<f32>) -> Result<()>,
    ) -> Result<()> {
        if node.begin > node.end {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        let (table, is_longest) = match self.middle.get(level) {
            Some(table) => (table, false),
            None => match &self.longest {
                Some(table) => (table, true),
                None => return Ok(()),
            },
        };
        let records = self.slice(&table.records)?;
        for index in node.begin..node.end {
            let position = record_position(table, index)?;
            let word = read_bits(records, position, table.word_bits)? as u32;
            context.push(word);
            if is_longest {
                visit(context, self.longest_prob(table, records, position)?, None)?;
            } else {
                let (prob, backoff, children) =
                    self.middle_values(table, records, index, position)?;
                visit(context, prob, Some(backoff))?;
                self.walk_children(level + 1, children, context, visit)?;
            }
            context.pop();
        }
        Ok(())
    }

    fn quantized(&self, table: usize, index: u64) -> Result<f32> {
        read_f32(&self.bytes, table + index as usize * size_of::<f32>())
            .ok_or(KenlmError::InvalidBinaryHeader)
    }
}

/// Finds `key` among the sorted keys at `low..high`, and returns its index and
/// what `read` returned with it. `max` is the highest possible key.
///
/// Keys are spread evenly, so the first guesses use their size. Damaged files
/// may have others, for which halving the range stays fast.
fn find_sorted<T>(
    mut low: u64,
    mut high: u64,
    key: u64,
    max: u64,
    mut read: impl FnMut(u64) -> Result<(u64, T)>,
) -> Result<Option<(u64, T)>> {
    const GUESSES: usize = 6;
    const SMALL: u64 = 4;
    let (mut low_key, mut high_key) = (0, max);
    let mut step = 0;
    while low < high {
        let size = high - low;
        let offset = if step < GUESSES && size > SMALL {
            let part =
                key.saturating_sub(low_key) as f64 / high_key.saturating_sub(low_key).max(1) as f64;
            ((part * size as f64) as u64).min(size - 1)
        } else {
            size / 2
        };
        step += 1;
        let index = low + offset;
        let (found, value) = read(index)?;
        match found.cmp(&key) {
            Ordering::Less => (low, low_key) = (index + 1, found),
            Ordering::Greater => (high, high_key) = (index, found),
            Ordering::Equal => return Ok(Some((index, value))),
        }
    }
    Ok(None)
}

pub(crate) fn sorted_vocab_lookup(vocab_bytes: &[u8], word: &str) -> Result<u32> {
    if word == "<unk>" {
        return Ok(0);
    }
    let entries = read_u64(vocab_bytes, 0).ok_or(KenlmError::InvalidBinaryHeader)?;
    if (vocab_bytes.len() / 8) as u64 <= entries {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let key = murmur_hash64a(word.as_bytes(), 0);
    let found = find_sorted(0, entries, key, u64::MAX, |index| {
        read_u64(vocab_bytes, 8 + index as usize * 8)
            .map(|hash| (hash, ()))
            .ok_or(KenlmError::InvalidBinaryHeader)
    })?;
    Ok(found.map_or(0, |(index, ())| (index + 1) as u32))
}

/// Returns the index of the record with `word` and its position in bits.
fn find_word(
    records: &[u8],
    table: &TrieTable,
    word: u32,
    node: TrieNodeRange,
    max_word: u32,
) -> Result<Option<(u64, usize)>> {
    find_sorted(
        node.begin,
        node.end,
        u64::from(word),
        u64::from(max_word),
        |index| {
            let position = record_position(table, index)?;
            Ok((read_bits(records, position, table.word_bits)?, position))
        },
    )
}

/// Returns the position in bits of the record at `index`.
fn record_position(table: &TrieTable, index: u64) -> Result<usize> {
    // Indexes come from the file, so the product may overflow.
    usize::try_from(index)
        .ok()
        .and_then(|index| index.checked_mul(table.record_bits))
        .ok_or(KenlmError::InvalidBinaryHeader)
}

/// Returns the high bits of the pointers of a record and the one after it. The
/// array has the first record for each value of these bits.
fn high_pointer_bits(pointers: &[u8], index: u64) -> Option<(u64, u64)> {
    // The array follows a header of 8 bytes and is padded by 7.
    let (firsts, _) = pointers
        .get(8..pointers.len().checked_sub(7)?)?
        .as_chunks::<8>();
    let first = |value: usize| firsts.get(value).map(|bytes| u64::from_le_bytes(*bytes));
    let begin = firsts.partition_point(|first| u64::from_le_bytes(*first) <= index);
    let mut end = begin;
    while first(end).is_some_and(|first| first <= index + 1) {
        end += 1;
    }
    Some((begin.checked_sub(1)? as u64, end.checked_sub(1)? as u64))
}

/// Scores `word` without the backoff of its context.
///
/// `backoffs` receives the backoffs of all matched n-grams by order. They are
/// what scoring the following word needs.
pub(crate) fn trie_score_except_backoff(
    trie: &TrieBinary,
    order: usize,
    context_rbegin: impl Iterator<Item = u32>,
    word: u32,
    backoffs: &mut Vec<f32>,
) -> Result<(f32, usize)> {
    let (mut prob, backoff, mut node) =
        trie.unigram(word).ok_or(KenlmError::InvalidBinaryHeader)?;
    backoffs.clear();
    backoffs.push(backoff);

    for (context_word, candidate_order) in context_rbegin.zip(2..) {
        if node.begin == node.end {
            break;
        }
        if candidate_order == order {
            if let Some(prob) = trie.longest(context_word, node)? {
                return Ok((prob, order));
            }
            break;
        }
        let Some(table) = trie.middle.get(candidate_order - 2) else {
            break;
        };
        let Some((found_prob, backoff, children)) = trie.middle(table, context_word, node)? else {
            break;
        };
        prob = found_prob;
        backoffs.push(backoff);
        node = children;
    }

    Ok((prob, backoffs.len()))
}

fn read_non_positive_float31(table: &[u8], bit_offset: usize) -> Result<f32> {
    let bits = read_bits(table, bit_offset, 31)? as u32;
    Ok(f32::from_bits(bits | 0x8000_0000))
}

fn read_bits(table: &[u8], bit_offset: usize, bit_width: usize) -> Result<u64> {
    bitpack_try_get(table, bit_offset, bit_width).ok_or(KenlmError::InvalidBinaryHeader)
}

#[cfg(test)]
mod tests {
    use super::find_sorted;

    #[test]
    fn sorted_keys_are_found_however_they_are_spread() {
        let even = (0..1000).map(|key| key * 7 + 3).collect::<Vec<_>>();
        let skewed = (0..60).map(|bit| 1_u64 << bit).collect::<Vec<_>>();
        let ends = [0, 1, 2, u64::MAX - 1, u64::MAX].to_vec();
        for keys in [even, skewed, ends, Vec::new()] {
            let max = keys.last().copied().unwrap_or(0);
            let find = |key| {
                let mut reads = 0;
                let found = find_sorted(0, keys.len() as u64, key, max, |index| {
                    reads += 1;
                    Ok((keys[index as usize], ()))
                });
                assert!(reads <= 6 + 11);
                found.unwrap().map(|(index, ())| index as usize)
            };
            for (index, key) in keys.iter().enumerate() {
                assert_eq!(find(*key), Some(index));
                for other in [key.wrapping_add(1), key.wrapping_sub(1)] {
                    assert_eq!(find(other), keys.binary_search(&other).ok());
                }
            }
        }
    }
}
