use crate::model::arpa_stream::{ArpaStream, ArpaUnigrams, NGramSource, Unigrams};
use crate::model::binary::blanks::Blanks;
use crate::model::binary::layout::{advance, probing_search_layout};
use crate::model::binary::probing_read::probing_combine_word_hash;
use crate::model::binary::shared::{
    BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE, PROBING_LONGEST_ENTRY_SIZE,
    PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE, PROBING_REST_WEIGHTS_SIZE,
    PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE, REST_PROBING_MIDDLE_ENTRY_SIZE, align8,
    probing_buckets, probing_middle_entry_size, probing_vocab_size, read_f32, write_kenlm_sanity,
};
use crate::model::binary::types::{
    BinaryMetadata, Buckets, HashedTable, ModelType, model_type_binary_id,
};
use crate::model::entry::Entry;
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
    let unigrams = Unigrams::of_model(model);
    let blanks = Blanks::of(model);
    let ngrams = |order| {
        model.ngrams.known(order).chain(
            blanks
                .order(order)
                .iter()
                .map(|(ids, entry)| (ids.as_slice(), *entry)),
        )
    };
    let counts = (2..=model.order)
        .map(|order| ngrams(order).count() as u64)
        .collect::<Vec<_>>();
    let mut tables = HashedTables::new(
        &unigrams.words,
        &counts,
        probing_multiplier,
        model_type,
        include_vocab,
    )?;
    for ((id, word), (prob, backoff)) in (0_u32..).zip(&unigrams.words).zip(&unigrams.weights) {
        let rest_cost = match rest_build {
            RestBuild::Lower([lower, ..]) => lower.score_ngram_words(&[(*word).to_owned()]),
            _ => *prob,
        };
        tables.write_unigram(id, *prob, *backoff, rest_cost);
    }
    for order in 2..=model.order {
        for (ids, entry) in ngrams(order) {
            let rest_cost = match rest_build {
                RestBuild::Lower(lower) if order < model.order => {
                    let words = model.ngrams.words_of(ids).cloned().collect::<Vec<_>>();
                    lower[order - 1].score_ngram_words(&words)
                }
                _ => entry.prob,
            };
            tables.insert(order, probing_key(ids), entry, rest_cost)?;
        }
    }
    // Longer n-grams first: they raise the rest costs of shorter ones, which
    // pass them on.
    let raise_rest = tables.rest && matches!(rest_build, RestBuild::Max);
    let mut keys = Vec::with_capacity(model.order);
    for order in (2..=model.order).rev() {
        for (ids, entry) in ngrams(order) {
            keys.clear();
            keys.extend(probing_keys(ids));
            let rest_cost = if order < model.order {
                tables.rest_cost(order, keys[order - 1])
            } else {
                Some(entry.prob)
            };
            tables.mark_suffix(&keys, rest_cost.filter(|_| raise_rest));
        }
    }
    Ok(tables.bytes)
}

/// Writes the hash tables while reading an ARPA file. The result is the same as
/// that of [`build_probing_binary`], without a model in memory.
pub(crate) fn stream_probing_binary(
    stream: &mut ArpaStream,
    unigrams: &ArpaUnigrams,
    probing_multiplier: f32,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    let unigrams = unigrams.view();
    let mut tables = HashedTables::new(
        &unigrams.words,
        stream.counts(),
        probing_multiplier,
        ModelType::Probing,
        include_vocab,
    )?;
    for (id, (prob, backoff)) in (0_u32..).zip(&unigrams.weights) {
        tables.write_unigram(id, *prob, *backoff, *prob);
    }
    drop(unigrams);
    let mut keys = Vec::with_capacity(stream.order());
    for order in 2..=stream.order() {
        stream.for_each(order, |ids, entry| {
            keys.clear();
            keys.extend(probing_keys(ids));
            // Pruned files may lack the context, which only a model can add.
            if order > 2 && tables.find(order - 1, keys[order - 2]).is_none() {
                return Err(KenlmError::InvalidBinaryHeader);
            }
            if !tables.insert(order, keys[order - 1], entry, entry.prob)? {
                // A repeated n-gram, or two with the same key.
                return Err(KenlmError::InvalidBinaryHeader);
            }
            tables.mark_suffix(&keys, None);
            Ok(())
        })?;
    }
    Ok(tables.bytes)
}

/// A file with hash tables that are being filled.
struct HashedTables {
    bytes: Vec<u8>,
    /// Offset of the unigrams.
    unigrams: usize,
    /// The hash tables, starting with bigrams.
    higher: Vec<HashedTable>,
    /// Whether all orders but the longest have rest costs.
    rest: bool,
}

/// Where the weights of an entry have their rest cost.
const REST_OFFSET: usize = 8;

impl HashedTables {
    /// Writes everything but the n-grams. `counts` starts with bigrams.
    fn new(
        words: &[&str],
        counts: &[u64],
        probing_multiplier: f32,
        model_type: ModelType,
        include_vocab: bool,
    ) -> Result<Self> {
        let order = counts.len() + 1;
        let metadata = BinaryMetadata {
            order,
            model_type,
            has_vocabulary: include_vocab,
            search_version: 0,
            counts: [&[words.len() as u64 - 1], counts].concat(),
            probing_multiplier,
            quant_bits: None,
            array_bits: None,
        };
        let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
        let vocab_size = probing_vocab_size(metadata.counts[0], probing_multiplier)?;
        let search_offset = advance(header_size, vocab_size)?;
        let (search_size, _, middle, longest) = probing_search_layout(&metadata, search_offset)?;
        let strings_offset = advance(search_offset, search_size)?;

        let mut bytes = file_buffer(strings_offset, words, include_vocab)?;
        write_kenlm_header(&mut bytes[..header_size], &metadata)?;
        write_probing_vocab(
            &mut bytes[header_size..search_offset],
            words,
            probing_multiplier,
        )?;
        let middle_size = probing_middle_entry_size(model_type)?;
        let higher = middle
            .into_iter()
            .map(|table| HashedTable::new(table, middle_size))
            .chain(longest.map(|table| HashedTable::new(table, PROBING_LONGEST_ENTRY_SIZE)))
            .collect::<Result<_>>()?;
        Ok(Self {
            bytes,
            unigrams: search_offset,
            higher,
            rest: model_type == ModelType::RestProbing,
        })
    }

    fn weights_size(&self) -> usize {
        if self.rest {
            PROBING_REST_WEIGHTS_SIZE
        } else {
            PROBING_PROB_BACKOFF_SIZE
        }
    }

    fn write_unigram(&mut self, id: u32, prob: f32, backoff: f32, rest: f32) {
        let size = self.weights_size();
        let offset = self.unigrams + id as usize * size;
        write_weights(&mut self.bytes[offset..offset + size], prob, backoff, rest);
    }

    /// Writes an n-gram and returns whether its key is new.
    fn insert(&mut self, order: usize, key: u64, entry: Entry, rest: f32) -> Result<bool> {
        let (offset, exists) = self
            .find_slot(order, key)
            .ok_or(KenlmError::InvalidBinaryHeader)?;
        let weights = offset + 8;
        self.bytes[offset..weights].copy_from_slice(&key.to_le_bytes());
        if order == self.higher.len() + 1 {
            self.bytes[weights..weights + 4]
                .copy_from_slice(&encode_independent_prob(entry.prob).to_le_bytes());
        } else {
            let size = self.weights_size();
            write_weights(
                &mut self.bytes[weights..weights + size],
                entry.prob,
                entry.backoff_or_zero(),
                rest,
            );
        }
        Ok(!exists)
    }

    /// Marks the longest suffix of an n-gram as one that longer n-grams extend
    /// to the left. `keys` has those of all suffixes and of the n-gram. With
    /// `rest` the rest cost of the suffix becomes at least that.
    ///
    /// The longest suffix does the same for shorter ones, so they need nothing.
    fn mark_suffix(&mut self, keys: &[u64], rest: Option<f32>) {
        // Every n-gram has the suffix that is one word shorter: models add it as
        // a blank, and streams fail without it.
        let longest = (2..keys.len())
            .rev()
            .find_map(|length| self.find(length, keys[length - 1]));
        let weights =
            longest.unwrap_or_else(|| self.unigrams + keys[0] as usize * self.weights_size());
        // The highest bit of the little-endian probability.
        self.bytes[weights + 3] &= 0x7f;
        if let Some(rest) = rest {
            let old = weights + REST_OFFSET..weights + REST_OFFSET + 4;
            if read_f32(&self.bytes, old.start).is_some_and(|old| old < rest) {
                self.bytes[old].copy_from_slice(&rest.to_le_bytes());
            }
        }
    }

    fn rest_cost(&self, order: usize, key: u64) -> Option<f32> {
        read_f32(&self.bytes, self.find(order, key)? + REST_OFFSET)
    }

    /// The offset of the weights of an n-gram.
    fn find(&self, order: usize, key: u64) -> Option<usize> {
        let (offset, exists) = self.find_slot(order, key)?;
        exists.then_some(offset + 8)
    }

    /// Like [`Buckets::find_slot`](crate::model::binary::types::Buckets::find_slot).
    fn find_slot(&self, order: usize, key: u64) -> Option<(usize, bool)> {
        let HashedTable { range, buckets } = &self.higher[order - 2];
        let table = &self.bytes[range.clone()];
        let (offset, exists) = if order == self.higher.len() + 1 {
            buckets.find_slot::<PROBING_LONGEST_ENTRY_SIZE>(table, key)
        } else if self.rest {
            buckets.find_slot::<REST_PROBING_MIDDLE_ENTRY_SIZE>(table, key)
        } else {
            buckets.find_slot::<PROBING_MIDDLE_ENTRY_SIZE>(table, key)
        }?;
        Some((range.start + offset, exists))
    }
}

/// Reserves a file with zeros up to `strings_offset`, and the words after that.
pub(crate) fn file_buffer(
    strings_offset: usize,
    words: &[&str],
    include_vocab: bool,
) -> Result<Vec<u8>> {
    let words = if include_vocab { words } else { &[] };
    let strings_size = words.iter().map(|word| word.len() + 1).sum();
    // The system provides zeros only for the pages that are used.
    let mut bytes = vec![0; advance(strings_offset, strings_size)?];
    let mut offset = strings_offset;
    for word in words {
        bytes[offset..offset + word.len()].copy_from_slice(word.as_bytes());
        offset += word.len() + 1;
    }
    Ok(bytes)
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

fn write_probing_vocab(table: &mut [u8], words: &[&str], probing_multiplier: f32) -> Result<()> {
    table[..4].copy_from_slice(&0_u32.to_le_bytes());
    table[4..8].copy_from_slice(&(words.len() as u32).to_le_bytes());
    let size = probing_buckets(words.len() as u64 - 1, probing_multiplier)? as usize
        * PROBING_VOCAB_ENTRY_SIZE;
    let entries = table
        .get_mut(align8(PROBING_VOCAB_HEADER_SIZE)..)
        .filter(|entries| entries.len() == size)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    let buckets = Buckets::new(size, PROBING_VOCAB_ENTRY_SIZE)?;
    for (id, word) in (0_u32..).zip(words).skip(1) {
        let key = murmur_hash64a(word.as_bytes(), 0);
        let (offset, _) = buckets
            .find_slot::<PROBING_VOCAB_ENTRY_SIZE>(entries, key)
            .ok_or(KenlmError::InvalidBinaryHeader)?;
        entries[offset..offset + 8].copy_from_slice(&key.to_le_bytes());
        entries[offset + 8..offset + 12].copy_from_slice(&id.to_le_bytes());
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
