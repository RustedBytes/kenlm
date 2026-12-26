use std::collections::{BTreeMap, HashMap};

use crate::model::binary::layout::probing_search_layout;
use crate::model::binary::probing_read::probing_combine_word_hash;
use crate::model::binary::shared::{
    BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE, PROBING_LONGEST_ENTRY_SIZE,
    PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE, PROBING_REST_WEIGHTS_SIZE,
    PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE, REST_PROBING_MIDDLE_ENTRY_SIZE, align8,
    probing_buckets, probing_vocab_size, read_u64, write_kenlm_sanity,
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
    let plan = build_probing_plan(model, rest_build)?;
    let metadata = BinaryMetadata {
        order: model.order,
        model_type,
        has_vocabulary: include_vocab,
        search_version: 0,
        counts: plan.counts.clone(),
        probing_multiplier,
        quant_bits: None,
        array_bits: None,
    };
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * model.order);
    let vocab_size = probing_vocab_size(plan.vocab.table_entries.len() as u64, probing_multiplier)?;
    let search_offset = header_size + vocab_size;
    let (search_size, unigram_size, middle_offsets, longest_offset) =
        probing_search_layout(&metadata, search_offset)?;

    let mut bytes = vec![0_u8; header_size];
    write_kenlm_header(&mut bytes, &metadata)?;
    bytes.resize(header_size + vocab_size, 0);
    write_probing_vocab(
        &mut bytes[header_size..header_size + vocab_size],
        &plan.vocab,
        probing_multiplier,
    )?;
    bytes.resize(search_offset + search_size, 0);
    write_hashed_unigrams(
        &mut bytes[search_offset..search_offset + unigram_size],
        &plan,
        model_type == ModelType::RestProbing,
    );
    for (idx, (offset, size)) in middle_offsets.iter().copied().enumerate() {
        write_hashed_middle_table(
            &mut bytes[offset..offset + size],
            &plan.middle[idx],
            model_type == ModelType::RestProbing,
        )?;
    }
    if let Some((offset, size)) = longest_offset {
        write_probing_longest_table(&mut bytes[offset..offset + size], &plan.longest)?;
    }
    if include_vocab {
        write_probing_vocab_strings(&mut bytes, &plan.vocab);
    }
    Ok(bytes)
}

fn build_probing_plan(model: &Model, rest_build: RestBuild<'_>) -> Result<ProbingWritePlan> {
    if let RestBuild::Lower(lower_models) = rest_build {
        validate_rest_lower_models(model, lower_models)?;
    }
    let vocab = build_probing_vocab(model)?;
    let mut unigrams = vec![
        ProbingWriteWeights {
            prob: model.unknown_missing_logprob,
            backoff: -0.0,
            rest: model.unknown_missing_logprob,
            independent_left: true,
        };
        vocab.words_by_id.len()
    ];
    let mut middle_maps =
        vec![BTreeMap::<u64, ProbingWriteWeights>::new(); model.order.saturating_sub(2)];
    let mut longest = BTreeMap::<u64, f32>::new();

    for (words, entry) in &model.entries {
        if words.len() == 1 {
            let Some(id) = vocab.ids.get(&words[0]).copied() else {
                continue;
            };
            unigrams[id as usize] = ProbingWriteWeights {
                prob: entry.prob,
                backoff: normalize_probing_backoff(entry.backoff_or_zero()),
                rest: entry.prob,
                independent_left: true,
            };
            continue;
        }
        if words.len() > model.order {
            continue;
        }
        let Some(key) = probing_key_for_words(words, &vocab.ids) else {
            continue;
        };
        if words.len() == model.order {
            longest.insert(key, entry.prob);
        } else {
            middle_maps[words.len() - 2].insert(
                key,
                ProbingWriteWeights {
                    prob: entry.prob,
                    backoff: normalize_probing_backoff(entry.backoff_or_zero()),
                    rest: entry.prob,
                    independent_left: true,
                },
            );
        }
    }

    match rest_build {
        RestBuild::Max => {
            apply_rest_max_to_plan(model, &vocab, &mut unigrams, &mut middle_maps, &longest);
        }
        RestBuild::Lower(lower_models) => {
            apply_rest_lower_to_plan(model, lower_models, &vocab, &mut unigrams, &mut middle_maps);
        }
    }

    let mut counts = vec![0_u64; model.order];
    counts[0] = vocab.words_by_id.len().saturating_sub(1) as u64;
    for (idx, middle) in middle_maps.iter().enumerate() {
        counts[idx + 1] = middle.len() as u64;
    }
    if model.order >= 2 {
        counts[model.order - 1] = longest.len() as u64;
    }
    Ok(ProbingWritePlan {
        vocab,
        counts,
        unigrams,
        middle: middle_maps
            .into_iter()
            .map(|map| map.into_iter().collect())
            .collect(),
        longest: longest.into_iter().collect(),
    })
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

fn apply_rest_max_to_plan(
    model: &Model,
    vocab: &ProbingWriteVocab,
    unigrams: &mut [ProbingWriteWeights],
    middle_maps: &mut [BTreeMap<u64, ProbingWriteWeights>],
    longest: &BTreeMap<u64, f32>,
) {
    let mut ngrams_by_descending_order = model
        .entries
        .keys()
        .filter(|words| words.len() >= 2 && words.len() <= model.order)
        .cloned()
        .collect::<Vec<_>>();
    ngrams_by_descending_order
        .sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    for words in ngrams_by_descending_order {
        let Some(source_rest) =
            probing_plan_rest_for_words(&words, vocab, middle_maps, longest, model.order)
        else {
            continue;
        };
        apply_rest_max_to_suffixes(
            &words,
            source_rest,
            vocab,
            unigrams,
            middle_maps,
            model.order,
        );
    }
}

fn apply_rest_lower_to_plan(
    model: &Model,
    lower_models: &[Model],
    vocab: &ProbingWriteVocab,
    unigrams: &mut [ProbingWriteWeights],
    middle_maps: &mut [BTreeMap<u64, ProbingWriteWeights>],
) {
    if let Some(unigram_model) = lower_models.first() {
        for (id, word) in vocab.words_by_id.iter().enumerate() {
            if let Some(weights) = unigrams.get_mut(id) {
                weights.rest = unigram_model.score_ngram_words(std::slice::from_ref(word));
            }
        }
    }

    for (words, entry) in &model.entries {
        if words.len() >= 2 && words.len() <= model.order {
            mark_suffixes_as_dependent(words, vocab, unigrams, middle_maps, model.order);
        }
        if words.len() < 2 || words.len() >= model.order {
            continue;
        }
        let Some(lower_model) = lower_models.get(words.len() - 1) else {
            continue;
        };
        let Some(key) = probing_key_for_words(words, &vocab.ids) else {
            continue;
        };
        if let Some(weights) = middle_maps
            .get_mut(words.len() - 2)
            .and_then(|middle| middle.get_mut(&key))
        {
            weights.rest = lower_model.score_ngram_words(words);
            weights.prob = entry.prob;
        }
    }
}

fn probing_plan_rest_for_words(
    words: &[String],
    vocab: &ProbingWriteVocab,
    middle_maps: &[BTreeMap<u64, ProbingWriteWeights>],
    longest: &BTreeMap<u64, f32>,
    order: usize,
) -> Option<f32> {
    let key = probing_key_for_words(words, &vocab.ids)?;
    if words.len() == order {
        longest.get(&key).copied()
    } else {
        middle_maps
            .get(words.len().checked_sub(2)?)?
            .get(&key)
            .map(|weights| weights.rest)
    }
}

fn apply_rest_max_to_suffixes(
    words: &[String],
    source_rest: f32,
    vocab: &ProbingWriteVocab,
    unigrams: &mut [ProbingWriteWeights],
    middle_maps: &mut [BTreeMap<u64, ProbingWriteWeights>],
    order: usize,
) {
    for suffix in (1..words.len()).map(|start| &words[start..]) {
        if suffix.len() == 1 {
            if let Some(id) = vocab.ids.get(&suffix[0]).copied()
                && let Some(weights) = unigrams.get_mut(id as usize)
            {
                weights.independent_left = false;
                if weights.rest < source_rest {
                    weights.rest = source_rest;
                }
            }
            continue;
        }
        if suffix.len() >= order {
            continue;
        }
        let Some(key) = probing_key_for_words(suffix, &vocab.ids) else {
            continue;
        };
        if let Some(weights) = middle_maps
            .get_mut(suffix.len() - 2)
            .and_then(|middle| middle.get_mut(&key))
        {
            weights.independent_left = false;
            if weights.rest < source_rest {
                weights.rest = source_rest;
            }
        }
    }
}

fn mark_suffixes_as_dependent(
    words: &[String],
    vocab: &ProbingWriteVocab,
    unigrams: &mut [ProbingWriteWeights],
    middle_maps: &mut [BTreeMap<u64, ProbingWriteWeights>],
    order: usize,
) {
    for suffix in (1..words.len()).map(|start| &words[start..]) {
        if suffix.len() == 1 {
            if let Some(id) = vocab.ids.get(&suffix[0]).copied()
                && let Some(weights) = unigrams.get_mut(id as usize)
            {
                weights.independent_left = false;
            }
            continue;
        }
        if suffix.len() >= order {
            continue;
        }
        let Some(key) = probing_key_for_words(suffix, &vocab.ids) else {
            continue;
        };
        if let Some(weights) = middle_maps
            .get_mut(suffix.len() - 2)
            .and_then(|middle| middle.get_mut(&key))
        {
            weights.independent_left = false;
        }
    }
}

pub(crate) fn build_probing_vocab(model: &Model) -> Result<ProbingWriteVocab> {
    let mut by_index = model.vocab.sorted_indices();
    by_index.sort_by_key(|(_, index)| *index);
    let mut words_by_id = Vec::new();
    let mut ids = HashMap::new();
    for (word, index) in by_index {
        let index = index as usize;
        if words_by_id.len() <= index {
            words_by_id.resize(index + 1, String::new());
        }
        words_by_id[index] = word.clone();
        ids.insert(word.clone(), index as u32);
    }
    if words_by_id.is_empty() {
        words_by_id.push("<unk>".to_owned());
        ids.insert("<unk>".to_owned(), 0);
    }
    if words_by_id[0].is_empty() {
        words_by_id[0] = "<unk>".to_owned();
        ids.insert("<unk>".to_owned(), 0);
    }
    let mut table_entries = Vec::new();
    for (id, word) in words_by_id.iter().enumerate().skip(1) {
        if word.is_empty() {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        table_entries.push((murmur_hash64a(word.as_bytes(), 0), id as u32));
    }
    Ok(ProbingWriteVocab {
        words_by_id,
        ids,
        table_entries,
    })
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

fn write_probing_vocab(
    table: &mut [u8],
    vocab: &ProbingWriteVocab,
    probing_multiplier: f32,
) -> Result<()> {
    table[..4].copy_from_slice(&0_u32.to_le_bytes());
    table[4..8].copy_from_slice(&(vocab.words_by_id.len() as u32).to_le_bytes());
    let buckets = probing_buckets(vocab.table_entries.len() as u64, probing_multiplier)? as usize;
    let entries = table
        .get_mut(align8(PROBING_VOCAB_HEADER_SIZE)..)
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    if entries.len() != buckets * PROBING_VOCAB_ENTRY_SIZE {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    for (key, value) in &vocab.table_entries {
        probing_insert_entry(entries, PROBING_VOCAB_ENTRY_SIZE, *key, |slot| {
            slot[..8].copy_from_slice(&key.to_le_bytes());
            slot[8..12].copy_from_slice(&value.to_le_bytes());
        })?;
    }
    Ok(())
}

fn write_hashed_unigrams(table: &mut [u8], plan: &ProbingWritePlan, rest: bool) {
    let entry_size = if rest {
        PROBING_REST_WEIGHTS_SIZE
    } else {
        PROBING_PROB_BACKOFF_SIZE
    };
    for (id, weights) in plan.unigrams.iter().enumerate() {
        let offset = id * entry_size;
        table[offset..offset + 4].copy_from_slice(
            &encode_probing_prob(weights.prob, weights.independent_left).to_le_bytes(),
        );
        table[offset + 4..offset + 8].copy_from_slice(&weights.backoff.to_le_bytes());
        if rest {
            table[offset + 8..offset + 12].copy_from_slice(&weights.rest.to_le_bytes());
        }
    }
}

fn write_hashed_middle_table(
    table: &mut [u8],
    entries: &[(u64, ProbingWriteWeights)],
    rest: bool,
) -> Result<()> {
    let entry_size = if rest {
        REST_PROBING_MIDDLE_ENTRY_SIZE
    } else {
        PROBING_MIDDLE_ENTRY_SIZE
    };
    for (key, weights) in entries {
        probing_insert_entry(table, entry_size, *key, |slot| {
            slot[..8].copy_from_slice(&key.to_le_bytes());
            slot[8..12].copy_from_slice(
                &encode_probing_prob(weights.prob, weights.independent_left).to_le_bytes(),
            );
            slot[12..16].copy_from_slice(&weights.backoff.to_le_bytes());
            if rest {
                slot[16..20].copy_from_slice(&weights.rest.to_le_bytes());
            }
        })?;
    }
    Ok(())
}

fn write_probing_longest_table(table: &mut [u8], entries: &[(u64, f32)]) -> Result<()> {
    for (key, prob) in entries {
        probing_insert_entry(table, PROBING_LONGEST_ENTRY_SIZE, *key, |slot| {
            slot[..8].copy_from_slice(&key.to_le_bytes());
            slot[8..12].copy_from_slice(&encode_probing_prob(*prob, true).to_le_bytes());
        })?;
    }
    Ok(())
}

fn probing_insert_entry(
    table: &mut [u8],
    entry_size: usize,
    key: u64,
    write: impl Fn(&mut [u8]),
) -> Result<()> {
    if key == 0 || table.is_empty() || !table.len().is_multiple_of(entry_size) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let buckets = table.len() / entry_size;
    let mut bucket = (key % buckets as u64) as usize;
    for _ in 0..buckets {
        let offset = bucket * entry_size;
        if read_u64(table, offset).ok_or(KenlmError::InvalidBinaryHeader)? == 0 {
            write(&mut table[offset..offset + entry_size]);
            return Ok(());
        }
        bucket += 1;
        if bucket == buckets {
            bucket = 0;
        }
    }
    Err(KenlmError::InvalidBinaryHeader)
}

fn encode_probing_prob(prob: f32, independent_left: bool) -> u32 {
    let bits = prob.to_bits() & 0x7fff_ffff;
    if independent_left {
        bits | 0x8000_0000
    } else {
        bits
    }
}

fn normalize_probing_backoff(backoff: f32) -> f32 {
    if backoff == 0.0 { -0.0 } else { backoff }
}

pub(crate) fn probing_key_for_words(words: &[String], ids: &HashMap<String, u32>) -> Option<u64> {
    let mut reversed = words.iter().rev();
    let first = u64::from(*ids.get(reversed.next()?)?);
    let mut key = first;
    for word in reversed {
        key = probing_combine_word_hash(key, *ids.get(word)?);
    }
    Some(key)
}

fn write_probing_vocab_strings(bytes: &mut Vec<u8>, vocab: &ProbingWriteVocab) {
    for word in &vocab.words_by_id {
        bytes.extend_from_slice(word.as_bytes());
        bytes.push(0);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ProbingWriteVocab {
    pub(crate) words_by_id: Vec<String>,
    pub(crate) ids: HashMap<String, u32>,
    pub(crate) table_entries: Vec<(u64, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbingWriteWeights {
    pub(crate) prob: f32,
    pub(crate) backoff: f32,
    pub(crate) rest: f32,
    pub(crate) independent_left: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ProbingWritePlan {
    pub(crate) vocab: ProbingWriteVocab,
    pub(crate) counts: Vec<u64>,
    pub(crate) unigrams: Vec<ProbingWriteWeights>,
    pub(crate) middle: Vec<Vec<(u64, ProbingWriteWeights)>>,
    pub(crate) longest: Vec<(u64, f32)>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RestBuild<'a> {
    Max,
    Lower(&'a [Model]),
}
