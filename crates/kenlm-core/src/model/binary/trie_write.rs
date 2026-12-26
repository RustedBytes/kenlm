mod quant;
mod records;
mod rows;

use crate::model::arpa_stream::{ArpaStream, ArpaUnigrams, NGramSource, Unigrams};
use crate::model::binary::layout::{
    advance, sorted_vocab_size, trie_quant_size, trie_search_layout,
};
use crate::model::binary::probing_write::{file_buffer, write_kenlm_header};
use crate::model::binary::shared::{
    BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE, QUANT_TRIE_VERSION, TRIE_UNIGRAM_ENTRY_SIZE,
    align8,
};
use crate::model::binary::types::{BinaryMetadata, ModelType};
use crate::model::entry::Entry;
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;
use crate::model::language_model::Model;

use quant::{QuantWriteTable, validate_quant_bits};
use records::{ChildPointers, RecordFormat, Values};
use rows::{Parents, Rows};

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
    let mut source = ModelNGrams::new(model);
    build(
        &mut source,
        Unigrams::of_model(model),
        options,
        include_vocab,
    )
}

/// Writes the trie while reading an ARPA file. The result is the same as that of
/// [`build_trie_binary`], with only one order in memory at a time.
pub(crate) fn stream_trie_binary(
    stream: &mut ArpaStream,
    unigrams: &ArpaUnigrams,
    options: TrieWriteOptions,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    build(stream, unigrams.view(), options, include_vocab)
}

/// The n-grams of a model that fit into a trie.
struct ModelNGrams<'a> {
    model: &'a Model,
    counts: Vec<u64>,
    /// Whether some n-grams lack the one without their first word. Tries have
    /// no place for them. Only pruned models have such.
    has_orphans: bool,
}

impl<'a> ModelNGrams<'a> {
    fn new(model: &'a Model) -> Self {
        let mut source = Self {
            model,
            counts: Vec::new(),
            has_orphans: (3..=model.order).any(|order| {
                model
                    .ngrams
                    .known(order)
                    .any(|(ids, _)| model.ngrams.get(&ids[1..]).is_none())
            }),
        };
        source.counts = (2..=model.order)
            .map(|order| source.fitting(order).count() as u64)
            .collect();
        source
    }

    fn fitting(&self, order: usize) -> impl Iterator<Item = (&[u32], Entry)> {
        self.model.ngrams.known(order).filter(move |(ids, _)| {
            !self.has_orphans
                || (1..order - 1).all(|start| self.model.ngrams.get(&ids[start..]).is_some())
        })
    }
}

impl NGramSource for ModelNGrams<'_> {
    fn counts(&self) -> &[u64] {
        &self.counts
    }

    fn for_each(
        &mut self,
        order: usize,
        mut callback: impl FnMut(&[u32], Entry) -> Result<()>,
    ) -> Result<()> {
        self.fitting(order)
            .try_for_each(|(ids, entry)| callback(ids, entry))
    }
}

fn build(
    source: &mut impl NGramSource,
    unigrams: Unigrams<'_>,
    options: TrieWriteOptions,
    include_vocab: bool,
) -> Result<Vec<u8>> {
    let order = source.counts().len() + 1;
    if order < 2 {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "TRIE writer requires at least a bigram model, got order {order}; use a probing binary instead"
        )));
    }
    if let Some(bits) = options.quant {
        validate_quant_bits(bits.prob)?;
        validate_quant_bits(bits.backoff)?;
    }
    let word_count = unigrams.words.len();
    let metadata = BinaryMetadata {
        order,
        model_type: options.model_type(),
        has_vocabulary: include_vocab,
        search_version: 1,
        counts: [&[word_count as u64], source.counts()].concat(),
        probing_multiplier: 1.5,
        quant_bits: options
            .quant
            .map(|bits| (bits.prob as usize, bits.backoff as usize)),
        array_bits: options.pointer_bits.map(usize::from),
    };
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    let search_offset = advance(header_size, sorted_vocab_size(word_count as u64)?)?;
    let (search_size, _, middle, longest) = trie_search_layout(&metadata, search_offset)?;

    let sorted = sort_words(&unigrams.words);
    let words = std::iter::once(unigrams.words[0])
        .chain(sorted.iter().map(|(_, word, _)| *word))
        .collect::<Vec<_>>();
    let mut bytes = file_buffer(advance(search_offset, search_size)?, &words, include_vocab)?;
    drop(words);
    write_kenlm_header(&mut bytes[..header_size], &metadata)?;

    let unigram_offset = search_offset + trie_quant_size(&metadata)?;
    let mut trie_ids = vec![0_u32; word_count];
    write_u64(&mut bytes, header_size, sorted.len() as u64);
    for (trie_id, (hash, _, id)) in (1_usize..).zip(&sorted) {
        write_u64(&mut bytes, header_size + trie_id * 8, *hash);
        trie_ids[*id as usize] = trie_id as u32;
    }
    drop(sorted);
    for (id, (prob, backoff)) in trie_ids.iter().zip(&unigrams.weights) {
        let offset = unigram_offset + *id as usize * TRIE_UNIGRAM_ENTRY_SIZE;
        bytes[offset..offset + 4].copy_from_slice(&prob.to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&backoff.to_le_bytes());
    }
    drop(unigrams);

    let mut quant_offset = search_offset;
    if let Some(bits) = options.quant {
        bytes[quant_offset..quant_offset + 3].copy_from_slice(&[
            QUANT_TRIE_VERSION,
            bits.prob,
            bits.backoff,
        ]);
        quant_offset += 8;
    }
    let mut write_quant_table = |bytes: &mut Vec<u8>, table: &QuantWriteTable| {
        for value in &table.values {
            bytes[quant_offset..quant_offset + 4].copy_from_slice(&value.to_le_bytes());
            quant_offset += 4;
        }
    };

    let mut parents = Parents::words(word_count);
    let mut pointers = ChildPointers::of_unigrams(unigram_offset);
    for (level, (offset, _)) in (2..=order).zip(middle.into_iter().chain(longest)) {
        let is_longest = level == order;
        let mut rows = Rows::new(level, metadata.counts[level - 1], !is_longest);
        source.for_each(level, |ids, entry| {
            rows.push(ids.iter().rev().map(|id| trie_ids[*id as usize]), entry)
        })?;
        rows.sort()?;

        let values = match options.quant {
            Some(bits) => {
                let probs = QuantWriteTable::from_values(rows.probs(), bits.prob);
                write_quant_table(&mut bytes, &probs);
                let backoffs = (!is_longest)
                    .then(|| QuantWriteTable::from_values(rows.backoffs(), bits.backoff));
                if let Some(backoffs) = &backoffs {
                    write_quant_table(&mut bytes, backoffs);
                }
                Values::Quantized {
                    probs,
                    prob_bits: usize::from(bits.prob),
                    backoffs,
                    backoff_bits: usize::from(bits.backoff),
                }
            }
            None => Values::Plain,
        };
        let format = RecordFormat::new(&metadata, level, offset, values);

        // Children are next to each other, in the order of the nodes above.
        let mut row = 0;
        for parent in 0..parents.len() {
            pointers.set(&mut bytes, parent, row as u64);
            while row < rows.len() && rows.is_child(row, &parents, parent) {
                format.write(&mut bytes, row, &rows);
                row += 1;
            }
        }
        // The last pointer is the end of the last node.
        pointers.set(&mut bytes, parents.len(), row as u64);
        pointers.finish()?;
        if row != rows.len() {
            // The node above some n-gram is missing.
            return Err(KenlmError::InvalidBinaryHeader);
        }
        if !is_longest {
            pointers = ChildPointers::of_records(&mut bytes, &metadata, level, &format)?;
            // Free the old ones before making new ones.
            drop(parents);
            parents = rows.into_parents();
        }
    }
    Ok(bytes)
}

/// Tries number words by hash, after `<unk>`. Returns hash, word and id.
fn sort_words<'a>(words: &[&'a str]) -> Vec<(u64, &'a str, u32)> {
    let mut sorted = (0_u32..)
        .zip(words)
        .skip(1)
        .map(|(id, word)| (murmur_hash64a(word.as_bytes(), 0), *word, id))
        .collect::<Vec<_>>();
    sorted.sort_unstable();
    sorted
}

fn write_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
