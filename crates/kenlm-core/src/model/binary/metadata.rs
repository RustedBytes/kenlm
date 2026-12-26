use std::fs::File;
use std::io::{Read, Seek};
use std::path::Path;

use crate::model::binary::layout::{
    advance, probing_search_layout, sorted_vocab_size, table_size, trie_middle_bhiksha_offsets,
    trie_quant_size, trie_search_layout,
};
use crate::model::binary::shared::{
    ARRAY_TRIE_VERSION, BINARY_MAGIC_PREFIX, BINARY_SANITY_SIZE, FIXED_WIDTH_PARAMETERS_SIZE,
    MAX_QUANT_BITS, QUANT_TRIE_VERSION, RUST_BINARY_MAGIC, RUST_BINARY_MAGIC_V1,
    TRIE_UNIGRAM_ENTRY_SIZE, align8, probing_vocab_size, read_f32, read_u32,
};
use crate::model::binary::types::{
    BinaryMetadata, ModelType, ProbingBinaryLayout, TrieBinaryLayout,
};
use crate::model::error::{KenlmError, Result};

/// Returns the type of a KenLM binary file, `None` for other files.
///
/// # Errors
///
/// Fails if the file cannot be read or has a damaged header.
pub fn recognize_binary_type<P: AsRef<Path>>(path: P) -> Result<Option<ModelType>> {
    Ok(read_binary_metadata(path)?.map(|metadata| metadata.model_type))
}

/// Reads the header of a KenLM binary file. Returns `None` for other files.
///
/// # Errors
///
/// Fails if the file cannot be read or has a damaged header.
pub fn read_binary_metadata<P: AsRef<Path>>(path: P) -> Result<Option<BinaryMetadata>> {
    let path = path.as_ref();
    if !recognize_binary(path)? {
        return Ok(None);
    }

    let mut file = File::open(path)?;
    let mut header = vec![0_u8; BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE];
    file.read_exact(&mut header)
        .map_err(|_| KenlmError::InvalidBinaryHeader)?;

    let fixed = &header[BINARY_SANITY_SIZE..];
    let order = fixed[0] as usize;
    let model_type = read_u32(fixed, 8)
        .and_then(|raw| ModelType::try_from(raw).ok())
        .ok_or(KenlmError::InvalidBinaryHeader)?;
    let has_vocabulary = *fixed.get(12).ok_or(KenlmError::InvalidBinaryHeader)? != 0;
    let search_version = read_u32(fixed, 16).ok_or(KenlmError::InvalidBinaryHeader)?;

    let mut counts_bytes = vec![0_u8; order * size_of::<u64>()];
    file.read_exact(&mut counts_bytes)
        .map_err(|_| KenlmError::InvalidBinaryHeader)?;
    let mut counts = Vec::with_capacity(order);
    for chunk in counts_bytes.as_chunks::<8>().0 {
        counts.push(u64::from_le_bytes(*chunk));
    }

    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * order);
    // Every n-gram takes at least one bit, whatever the format.
    let file_bits = file.metadata()?.len().saturating_mul(8);
    if counts.is_empty() || counts.iter().any(|count| *count > file_bits) {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let search_offset = advance(header_size, sorted_vocab_size(counts[0])?)?;

    let quant_bits = if matches!(model_type, ModelType::QuantTrie | ModelType::QuantArrayTrie) {
        let mut quant_header = [0_u8; 3];
        file.seek(std::io::SeekFrom::Start(search_offset as u64))?;
        file.read_exact(&mut quant_header)
            .map_err(|_| KenlmError::InvalidBinaryHeader)?;
        let bits = 1..=MAX_QUANT_BITS;
        if quant_header[0] != QUANT_TRIE_VERSION
            || !bits.contains(&quant_header[1])
            || !bits.contains(&quant_header[2])
        {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        Some((quant_header[1] as usize, quant_header[2] as usize))
    } else {
        None
    };
    let array_bits =
        if matches!(model_type, ModelType::ArrayTrie | ModelType::QuantArrayTrie) && order > 2 {
            let quant_size = quant_bits.map_or(0, |(prob_bits, backoff_bits)| {
                8 + (order.saturating_sub(2))
                    * (((1usize) << prob_bits) + ((1usize) << backoff_bits))
                    * size_of::<f32>()
                    + ((1usize) << prob_bits) * size_of::<f32>()
            });
            let first_middle_offset = advance(
                search_offset,
                quant_size + table_size(counts[0], 2, TRIE_UNIGRAM_ENTRY_SIZE)?,
            )?;
            let mut array_header = [0_u8; 2];
            file.seek(std::io::SeekFrom::Start(first_middle_offset as u64))?;
            file.read_exact(&mut array_header)
                .map_err(|_| KenlmError::InvalidBinaryHeader)?;
            if array_header[0] != ARRAY_TRIE_VERSION {
                return Err(KenlmError::InvalidBinaryHeader);
            }
            Some(array_header[1] as usize)
        } else {
            None
        };

    Ok(Some(BinaryMetadata {
        order,
        model_type,
        has_vocabulary,
        search_version,
        counts,
        probing_multiplier: read_f32(fixed, 4).ok_or(KenlmError::InvalidBinaryHeader)?,
        quant_bits,
        array_bits,
    }))
}

/// Locates the tables of a probing file. Returns `None` for files that are not
/// KenLM binary files.
///
/// # Errors
///
/// Fails for other types and for damaged files.
pub fn probing_binary_layout<P: AsRef<Path>>(path: P) -> Result<Option<ProbingBinaryLayout>> {
    let path = path.as_ref();
    let Some(metadata) = read_binary_metadata(path)? else {
        return Ok(None);
    };
    if !matches!(
        metadata.model_type,
        ModelType::Probing | ModelType::RestProbing
    ) {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "only PROBING/REST_PROBING binaries are layout-checked, got {:?}",
            metadata.model_type
        )));
    }
    if metadata.search_version != 0 {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "PROBING search version {} is unsupported",
            metadata.search_version
        )));
    }
    if metadata.order == 0 || metadata.counts.is_empty() {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let file_size = File::open(path)?.metadata()?.len() as usize;
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * metadata.order);
    let vocab_size = probing_vocab_size(metadata.counts[0], metadata.probing_multiplier)?;
    let search_offset = advance(header_size, vocab_size)?;
    let (search_size, unigram_size, middle_table_offsets, longest_table_offset) =
        probing_search_layout(&metadata, search_offset)?;
    let vocab_string_offset = advance(search_offset, search_size)?;
    if file_size < vocab_string_offset {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(Some(ProbingBinaryLayout {
        header_offset: 0,
        vocab_offset: header_size,
        vocab_size,
        search_offset,
        search_size,
        vocab_string_offset,
        unigram_offset: search_offset,
        unigram_size,
        middle_table_offsets,
        longest_table_offset,
    }))
}

/// Locates the tables of a trie file. Returns `None` for files that are not
/// KenLM binary files.
///
/// # Errors
///
/// Fails for other types and for damaged files.
pub fn trie_binary_layout<P: AsRef<Path>>(path: P) -> Result<Option<TrieBinaryLayout>> {
    let path = path.as_ref();
    let Some(metadata) = read_binary_metadata(path)? else {
        return Ok(None);
    };
    if !matches!(
        metadata.model_type,
        ModelType::Trie | ModelType::QuantTrie | ModelType::ArrayTrie | ModelType::QuantArrayTrie
    ) {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "only trie-family binaries are layout-checked, got {:?}",
            metadata.model_type
        )));
    }
    if metadata.search_version != 1 {
        return Err(KenlmError::UnsupportedBinaryLayout(format!(
            "TRIE search version {} is unsupported",
            metadata.search_version
        )));
    }
    if metadata.order == 0 || metadata.counts.is_empty() {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    let file_size = File::open(path)?.metadata()?.len() as usize;
    let header_size = align8(BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE + 8 * metadata.order);
    let vocab_size = sorted_vocab_size(metadata.counts[0])?;
    let search_offset = advance(header_size, vocab_size)?;
    let quant_size = trie_quant_size(&metadata)?;
    let (search_size, unigram_size, middle_offsets, longest_offset) =
        trie_search_layout(&metadata, search_offset)?;
    let middle_bhiksha_offsets = trie_middle_bhiksha_offsets(&metadata, &middle_offsets)?;
    let vocab_string_offset = advance(search_offset, search_size)?;
    if file_size < vocab_string_offset {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(Some(TrieBinaryLayout {
        header_offset: 0,
        vocab_offset: header_size,
        vocab_size,
        search_offset,
        search_size,
        vocab_string_offset,
        quant_offset: if matches!(
            metadata.model_type,
            ModelType::QuantTrie | ModelType::QuantArrayTrie
        ) {
            Some(search_offset)
        } else {
            None
        },
        quant_size,
        unigram_offset: search_offset + quant_size,
        unigram_size,
        middle_offsets,
        middle_bhiksha_offsets,
        longest_offset,
    }))
}

/// Whether a file is a KenLM binary file.
///
/// # Errors
///
/// Fails if the file cannot be read.
pub fn recognize_binary<P: AsRef<Path>>(path: P) -> Result<bool> {
    let mut file = File::open(path)?;
    let mut magic = [0_u8; BINARY_MAGIC_PREFIX.len()];
    let read = file.read(&mut magic)?;
    Ok(read == magic.len() && magic == BINARY_MAGIC_PREFIX)
}

/// Whether a file is a cache written by
/// [`Model::write_rust_binary`](crate::Model::write_rust_binary).
///
/// # Errors
///
/// Fails if the file cannot be read.
pub fn is_rust_binary<P: AsRef<Path>>(path: P) -> Result<bool> {
    let mut file = File::open(path)?;
    let mut magic = vec![0_u8; RUST_BINARY_MAGIC.len()];
    let read = file.read(&mut magic)?;
    Ok(read == magic.len() && (magic == RUST_BINARY_MAGIC || magic == RUST_BINARY_MAGIC_V1))
}
