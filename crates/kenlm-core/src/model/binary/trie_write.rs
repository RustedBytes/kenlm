mod plan;
mod quant;
mod tables;

use crate::model::binary::layout::{sorted_vocab_size, trie_quant_size, trie_search_layout};
use crate::model::binary::probing_write::write_kenlm_header;
use crate::model::binary::shared::{BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE, align8};
use crate::model::binary::types::{BinaryMetadata, ModelType};
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;

use plan::build_trie_plan;
use quant::{build_quant_write_plan, validate_quant_bits, write_quant_trie_tables};
use tables::{
    write_sorted_trie_vocab, write_trie_longest, write_trie_middle, write_trie_unigrams,
    write_trie_vocab_strings,
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct QuantBits {
    pub(crate) prob: u8,
    pub(crate) backoff: u8,
}

/// Selects among the four KenLM trie variants.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TrieWriteOptions {
    /// Quantize probabilities and backoffs.
    pub(crate) quant: Option<QuantBits>,
    /// Compress child pointers with a Bhiksha array of at most this many bits.
    pub(crate) pointer_bits: Option<u8>,
}

impl TrieWriteOptions {
    fn model_type(self) -> ModelType {
        match (self.quant, self.pointer_bits) {
            (None, None) => ModelType::Trie,
            (Some(_), None) => ModelType::QuantTrie,
            (None, Some(_)) => ModelType::ArrayTrie,
            (Some(_), Some(_)) => ModelType::QuantArrayTrie,
        }
    }
}

pub(crate) fn build_trie_binary(
    model: &Model,
    options: TrieWriteOptions,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    if model.order < 2 {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "TRIE writer requires at least a bigram model, got order {}; use a probing binary instead",
            model.order
        )));
    }
    if let Some(bits) = options.quant {
        validate_quant_bits(bits.prob)?;
        validate_quant_bits(bits.backoff)?;
    }
    let plan = build_trie_plan(model)?;
    let quant = options
        .quant
        .map(|bits| build_quant_write_plan(&plan, model.order, bits.prob, bits.backoff));
    let metadata = BinaryMetadata {
        order: model.order,
        model_type: options.model_type(),
        has_vocabulary: include_vocab,
        search_version: 1,
        counts: plan.counts.clone(),
        probing_multiplier: 1.5,
        quant_bits: options
            .quant
            .map(|bits| (bits.prob as usize, bits.backoff as usize)),
        array_bits: options.pointer_bits.map(usize::from),
    };

    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * model.order);
    let vocab_size = sorted_vocab_size(plan.vocab.words_by_id.len() as u64)?;
    let search_offset = header_size + vocab_size;
    let (search_size, unigram_size, middle_offsets, longest_offset) =
        trie_search_layout(&metadata, search_offset)?;

    let mut bytes = vec![0_u8; header_size];
    write_kenlm_header(&mut bytes, &metadata)?;
    write_sorted_trie_vocab(&mut bytes, &plan.vocab);
    bytes.resize(search_offset + search_size, 0);

    let unigram_offset = search_offset + trie_quant_size(&metadata)?;
    if let Some(quant) = &quant {
        write_quant_trie_tables(&mut bytes[search_offset..unigram_offset], quant)?;
    }
    write_trie_unigrams(
        &mut bytes[unigram_offset..unigram_offset + unigram_size],
        &plan,
    )?;
    for (level, (offset, size)) in (2..model.order).zip(middle_offsets) {
        write_trie_middle(
            &mut bytes[offset..offset + size],
            &plan,
            quant.as_ref(),
            level,
            options.pointer_bits,
        )?;
    }
    if let Some((offset, size)) = longest_offset {
        write_trie_longest(
            &mut bytes[offset..offset + size],
            &plan,
            quant.as_ref(),
            model.order,
        );
    }
    if include_vocab {
        write_trie_vocab_strings(&mut bytes, &plan.vocab);
    }
    Ok(bytes)
}
