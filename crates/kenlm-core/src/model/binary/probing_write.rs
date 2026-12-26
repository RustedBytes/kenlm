use crate::model::binary::layout::probing_search_layout;
use crate::model::binary::probing_read::probing_combine_word_hash;
use crate::model::binary::shared::{
    BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE, PROBING_LONGEST_ENTRY_SIZE,
    PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE, PROBING_REST_WEIGHTS_SIZE,
    PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE, REST_PROBING_MIDDLE_ENTRY_SIZE, align8,
    probing_buckets, probing_vocab_size, read_f32, read_u64, write_kenlm_sanity,
};
use crate::model::binary::types::{BinaryMetadata, ModelType, model_type_binary_id};
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;
use crate::model::language_model::Model;

pub(crate) fn build_probing_binary(
    model: &Model,
    probing_multiplier: f32,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    build_hashed_binary(
        model,
        probing_multiplier,
        ModelType::Probing,
        RestBuild::Max,
        include_vocab,
    )
}

pub(crate) fn build_rest_probing_binary(
    model: &Model,
    probing_multiplier: f32,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    build_hashed_binary(
        model,
        probing_multiplier,
        ModelType::RestProbing,
        RestBuild::Max,
        include_vocab,
    )
}

pub(crate) fn build_rest_probing_binary_with_lower(
    model: &Model,
    probing_multiplier: f32,
    lower_models: &[Model],
    include_vocab: bool,
) -> Result<Vec<u8>> {
    build_hashed_binary(
        model,
        probing_multiplier,
        ModelType::RestProbing,
        RestBuild::Lower(lower_models),
        include_vocab,
    )
}

fn build_hashed_binary(
    model: &Model,
    probing_multiplier: f32,
    model_type: ModelType,
    rest_build: RestBuild<'_>,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    if let RestBuild::Lower(lower_models) = rest_build {
        validate_rest_lower_models(model, lower_models)?;
    }
    let words = model.ngrams.vocabulary_words();
    let mut counts = vec![(words.len() - 1) as u64];
    counts.extend((2..=model.order).map(|order| model.ngrams.known(order).count() as u64));
    let metadata = BinaryMetadata {
        order: model.order,
        model_type,
        has_vocabulary: include_vocab,
        search_version: 0,
        counts,
        probing_multiplier,
        quant_bits: None,
        array_bits: None,
    };
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * model.order);
    let vocab_size = probing_vocab_size(metadata.counts[0], probing_multiplier)?;
    let search_offset = header_size + vocab_size;
    let (search_size, _, middle, longest) = probing_search_layout(&metadata, search_offset)?;

    let strings_size = words.iter().map(|word| word.len() + 1).sum::<usize>();
    let mut bytes = Vec::with_capacity(
        search_offset + search_size + if include_vocab { strings_size } else { 0 },
    );
    bytes.resize(search_offset + search_size, 0);
    write_kenlm_header(&mut bytes[..header_size], &metadata)?;
    write_probing_vocab(
        &mut bytes[header_size..search_offset],
        words,
        probing_multiplier,
    )?;
    let rest = model_type == ModelType::RestProbing;
    let mut tables = HashedTables {
        bytes: &mut bytes,
        unigrams: search_offset,
        // An order without n-grams still has a bucket.
        higher: middle.into_iter().chain(longest).collect(),
        order: model.order,
        rest,
    };
    tables.write_unigrams(model, words, rest_build);
    for order in 2..=model.order {
        tables.write_ngrams(model, order, rest_build)?;
    }
    // Longer n-grams first: they raise the rest costs of shorter ones, which
    // pass them on.
    let raise_rest = rest && matches!(rest_build, RestBuild::Max);
    for order in (2..=model.order).rev() {
        tables.mark_suffixes(model, order, raise_rest)?;
    }
    if include_vocab {
        for word in words {
            bytes.extend_from_slice(word.as_bytes());
            bytes.push(0);
        }
    }
    Ok(bytes)
}

/// The search tables inside the file.
struct HashedTables<'a> {
    bytes: &'a mut [u8],
    /// Offset of the unigrams.
    unigrams: usize,
    /// Offset and size of the hash tables, starting with bigrams.
    higher: Vec<(usize, usize)>,
    order: usize,
    /// Whether all orders but the longest have rest costs.
    rest: bool,
}

/// Where the weights of an entry have their rest cost.
const REST_OFFSET: usize = 8;

impl HashedTables<'_> {
    fn weights_size(&self) -> usize {
        if self.rest {
            PROBING_REST_WEIGHTS_SIZE
        } else {
            PROBING_PROB_BACKOFF_SIZE
        }
    }

    fn entry_size(&self, order: usize) -> usize {
        if order == self.order {
            PROBING_LONGEST_ENTRY_SIZE
        } else if self.rest {
            REST_PROBING_MIDDLE_ENTRY_SIZE
        } else {
            PROBING_MIDDLE_ENTRY_SIZE
        }
    }

    fn write_unigrams(&mut self, model: &Model, words: &[String], rest_build: RestBuild<'_>) {
        let size = self.weights_size();
        for (id, word) in (0_u32..).zip(words) {
            let (prob, backoff) = match model.ngrams.get(&[id]) {
                Some(entry) => (entry.prob, entry.backoff_or_zero()),
                None => (model.unknown_missing_logprob, 0.0),
            };
            let rest_cost = match rest_build {
                RestBuild::Lower([lower, ..]) => {
                    lower.score_ngram_words(std::slice::from_ref(word))
                }
                _ => prob,
            };
            let offset = self.unigrams + id as usize * size;
            write_weights(
                &mut self.bytes[offset..offset + size],
                prob,
                backoff,
                rest_cost,
            );
        }
    }

    fn write_ngrams(
        &mut self,
        model: &Model,
        order: usize,
        rest_build: RestBuild<'_>,
    ) -> Result<()> {
        let (offset, size) = self.higher[order - 2];
        let entry_size = self.entry_size(order);
        let table = &mut self.bytes[offset..offset + size];
        for (ids, entry) in model.ngrams.known(order) {
            let key = probing_key(ids);
            let slot = probing_insert_entry(table, entry_size, key)?;
            slot[..8].copy_from_slice(&key.to_le_bytes());
            if order == self.order {
                slot[8..].copy_from_slice(&encode_independent_prob(entry.prob).to_le_bytes());
                continue;
            }
            let rest_cost = match rest_build {
                RestBuild::Lower(lower) => {
                    let words = model.ngrams.words_of(ids).cloned().collect::<Vec<_>>();
                    lower[order - 1].score_ngram_words(&words)
                }
                RestBuild::Max => entry.prob,
            };
            write_weights(
                &mut slot[8..],
                entry.prob,
                entry.backoff_or_zero(),
                rest_cost,
            );
        }
        Ok(())
    }

    /// Marks the n-grams that longer ones extend to the left. With `raise_rest`
    /// their rest cost becomes at least that of the longer n-gram.
    fn mark_suffixes(&mut self, model: &Model, order: usize, raise_rest: bool) -> Result<()> {
        let mut keys = Vec::with_capacity(order);
        for (ids, entry) in model.ngrams.known(order) {
            keys.clear();
            keys.extend(probing_keys(ids));
            let rest_cost = if !raise_rest || order == self.order {
                entry.prob
            } else {
                let weights = self
                    .find(order, keys[order - 1])
                    .ok_or(KenlmError::InvalidBinaryHeader)?;
                read_f32(self.bytes, weights + REST_OFFSET)
                    .ok_or(KenlmError::InvalidBinaryHeader)?
            };
            // The longest suffix does the same for shorter ones. It is missing
            // only from pruned models.
            let longest = (2..order)
                .rev()
                .find_map(|length| self.find(length, keys[length - 1]));
            let weights =
                longest.unwrap_or_else(|| self.unigrams + keys[0] as usize * self.weights_size());
            // The highest bit of the little-endian probability.
            self.bytes[weights + 3] &= 0x7f;
            if raise_rest {
                let old = weights + REST_OFFSET..weights + REST_OFFSET + 4;
                if read_f32(self.bytes, old.start).is_some_and(|old| old < rest_cost) {
                    self.bytes[old].copy_from_slice(&rest_cost.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// The offset of the weights of an n-gram that is not one of the longest.
    fn find(&self, order: usize, key: u64) -> Option<usize> {
        let (offset, size) = self.higher[order - 2];
        let entry_size = self.entry_size(order);
        let table = &self.bytes[offset..offset + size];
        let slot = find_bucket(table, entry_size, key)?;
        (read_u64(table, slot)? == key).then_some(offset + slot + 8)
    }
}

fn validate_rest_lower_models(model: &Model, lower_models: &[Model]) -> Result<()> {
    let expected = model.order.saturating_sub(1);
    if lower_models.len() != expected {
        return Err(KenlmError::RestLowerModelCountMismatch {
            expected,
            actual: lower_models.len(),
        });
    }
    for (idx, lower) in lower_models.iter().enumerate() {
        let expected_order = idx + 1;
        if lower.order != expected_order {
            return Err(KenlmError::RestLowerModelOrderMismatch {
                index: idx,
                expected: expected_order,
                actual: lower.order,
            });
        }
    }
    Ok(())
}

pub(crate) fn write_kenlm_header(bytes: &mut [u8], metadata: &BinaryMetadata) -> Result<()> {
    if bytes.len() < align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * metadata.order) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    write_kenlm_sanity(bytes)?;
    bytes[BINARY_SANITY_SIZE] = metadata.order as u8;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8]
        .copy_from_slice(&metadata.probing_multiplier.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12]
        .copy_from_slice(&model_type_binary_id(metadata.model_type).to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = u8::from(metadata.has_vocabulary);
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20]
        .copy_from_slice(&metadata.search_version.to_le_bytes());
    let mut count_offset = BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE;
    for count in &metadata.counts {
        bytes[count_offset..count_offset + 8].copy_from_slice(&count.to_le_bytes());
        count_offset += 8;
    }
    Ok(())
}

fn write_probing_vocab(table: &mut [u8], words: &[String], probing_multiplier: f32) -> Result<()> {
    table[..4].copy_from_slice(&0_u32.to_le_bytes());
    table[4..8].copy_from_slice(&(words.len() as u32).to_le_bytes());
    let buckets = probing_buckets(words.len() as u64 - 1, probing_multiplier)? as usize;
    let entries = table
        .get_mut(align8(PROBING_VOCAB_HEADER_SIZE)..)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    if entries.len() != buckets * PROBING_VOCAB_ENTRY_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    for (id, word) in (0_u32..).zip(words).skip(1) {
        let key = murmur_hash64a(word.as_bytes(), 0);
        let slot = probing_insert_entry(entries, PROBING_VOCAB_ENTRY_SIZE, key)?;
        slot[..8].copy_from_slice(&key.to_le_bytes());
        slot[8..].copy_from_slice(&id.to_le_bytes());
    }
    Ok(())
}

/// Writes the weights of an n-gram that no longer one extends yet. There is a
/// rest cost if `slot` has space for it.
fn write_weights(slot: &mut [u8], prob: f32, backoff: f32, rest: f32) {
    slot[..4].copy_from_slice(&encode_independent_prob(prob).to_le_bytes());
    slot[4..8].copy_from_slice(&normalize_probing_backoff(backoff).to_le_bytes());
    if let Some(slot) = slot.get_mut(REST_OFFSET..REST_OFFSET + 4) {
        slot.copy_from_slice(&rest.to_le_bytes());
    }
}

/// Finds the slot of a key or the free slot where it belongs.
fn find_bucket(table: &[u8], entry_size: usize, key: u64) -> Option<usize> {
    let buckets = table.len() / entry_size;
    let mut bucket = key.checked_rem(buckets as u64)? as usize;
    for _ in 0..buckets {
        let offset = bucket * entry_size;
        let found = read_u64(table, offset)?;
        if found == 0 || found == key {
            return Some(offset);
        }
        bucket += 1;
        if bucket == buckets {
            bucket = 0;
        }
    }
    None
}

/// Returns the slot for a new key. The caller has to write the key.
fn probing_insert_entry(table: &mut [u8], entry_size: usize, key: u64) -> Result<&mut [u8]> {
    if key == 0 || !table.len().is_multiple_of(entry_size) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    find_bucket(table, entry_size, key)
        .and_then(|offset| table.get_mut(offset..offset + entry_size))
        .ok_or(KenlmError::InvalidBinaryHeader)
}

/// The sign bit means that no longer n-gram extends this one to the left.
fn encode_independent_prob(prob: f32) -> u32 {
    prob.to_bits() | 0x8000_0000
}

fn normalize_probing_backoff(backoff: f32) -> f32 {
    if backoff == 0.0 { -0.0 } else { backoff }
}

/// The keys of the last word, the last two words and so on.
fn probing_keys(ids: &[u32]) -> impl Iterator<Item = u64> {
    let mut key = None;
    ids.iter().rev().map(move |id| {
        let next = key.map_or(u64::from(*id), |key| probing_combine_word_hash(key, *id));
        key = Some(next);
        next
    })
}

/// The key of a whole n-gram.
pub(crate) fn probing_key(ids: &[u32]) -> u64 {
    probing_keys(ids).last().unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RestBuild<'a> {
    /// The highest probability among longer n-grams.
    Max,
    /// The probability in models of lower orders.
    Lower(&'a [Model]),
}
