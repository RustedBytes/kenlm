use std::fs::File;
use std::path::Path;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::layout::check_vocab_strings;
use crate::model::binary::metadata::{
    is_rust_binary, probing_binary_layout, read_binary_metadata, recognize_binary,
    trie_binary_layout,
};
use crate::model::binary::probing_read::probing_vocab_header;
use crate::model::binary::shared::{
    PROBING_LONGEST_ENTRY_SIZE, PROBING_VOCAB_ENTRY_SIZE, PROBING_VOCAB_HEADER_SIZE,
    open_arpa_reader, probing_middle_entry_size,
};
use crate::model::binary::types::{
    BinaryMetadata, Buckets, HashedTable, ModelType, ProbingBinary, TrieBinary,
};
use crate::model::config::Config;
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;
use crate::model::ngram_table::NGramTables;
use crate::model::vocabulary::{BinaryVocabulary, Vocabulary};

impl Model {
    /// Loads an ARPA file, a KenLM binary file or a Rust cache file.
    ///
    /// The contents decide about the binary formats. ARPA files may be compressed
    /// as `.gz`, `.bz2`, `.xz` or `.zst` if the Cargo features are enabled.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read, is damaged or has an unsupported format.
    ///
    /// ```no_run
    /// let model = kenlm_core::Model::load("model.arpa")?;
    /// println!("{}", model.score_sentence("hello world", true, true));
    /// # Ok::<_, kenlm_core::KenlmError>(())
    /// ```
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::load_with_config(path, &Config::default())
    }

    /// Like [`load`](Self::load) with options.
    ///
    /// # Errors
    ///
    /// See [`load`](Self::load).
    pub fn load_with_config<P: AsRef<Path>>(path: P, config: &Config) -> Result<Self> {
        let path = path.as_ref();
        if is_rust_binary(path)? {
            log::info!("loading Rust binary model from {}", path.display());
            return Self::load_rust_binary_with_config(path, config);
        }
        if recognize_binary(path)? {
            log::info!("loading KenLM binary model from {}", path.display());
            return Self::load_kenlm_binary_with_config(path, config);
        }

        log::info!("loading ARPA model from {}", path.display());
        Self::from_arpa_reader_with_config(open_arpa_reader(path)?, config)
    }

    /// Loads a KenLM binary file of any type.
    ///
    /// # Errors
    ///
    /// Fails if the file is not a valid KenLM binary file.
    pub fn load_kenlm_binary<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::load_kenlm_binary_with_config(path, &Config::default())
    }

    /// Loads a KenLM binary file.
    ///
    /// Depending on [`Config::load_method`] the file is memory-mapped, which
    /// lets processes share one copy. It must not be modified in place then.
    pub fn load_kenlm_binary_with_config<P: AsRef<Path>>(path: P, config: &Config) -> Result<Self> {
        let path = path.as_ref();
        let metadata = read_binary_metadata(path)?.ok_or(KenlmError::InvalidBinaryHeader)?;
        match metadata.model_type {
            ModelType::Probing | ModelType::RestProbing => {
                load_probing_binary(path, metadata, config)
            }
            ModelType::Trie
            | ModelType::QuantTrie
            | ModelType::ArrayTrie
            | ModelType::QuantArrayTrie => load_trie_binary(path, metadata, config),
        }
    }

    /// Loads a KenLM binary file with hash tables (probing or rest probing).
    ///
    /// # Errors
    ///
    /// Fails for other types and for damaged files.
    pub fn load_probing_binary<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let metadata = read_binary_metadata(path)?.ok_or(KenlmError::InvalidBinaryHeader)?;
        load_probing_binary(path, metadata, &Config::default())
    }

    /// Loads a KenLM binary file with any kind of trie.
    ///
    /// # Errors
    ///
    /// Fails for other types and for damaged files.
    pub fn load_trie_binary<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let metadata = read_binary_metadata(path)?.ok_or(KenlmError::InvalidBinaryHeader)?;
        load_trie_binary(path, metadata, &Config::default())
    }
}

fn load_probing_binary(path: &Path, metadata: BinaryMetadata, config: &Config) -> Result<Model> {
    if !matches!(
        metadata.model_type,
        ModelType::Probing | ModelType::RestProbing
    ) {
        return Err(KenlmError::BinaryNotImplemented);
    }
    let layout = probing_binary_layout(path)?.ok_or(KenlmError::InvalidBinaryHeader)?;
    let bytes = ModelBytes::load(File::open(path)?, config.load_method)?;
    let vocab_range = layout.vocab_offset..layout.vocab_offset + layout.vocab_size;
    let header = probing_vocab_header(
        bytes
            .get(vocab_range.clone())
            .ok_or(KenlmError::InvalidBinaryHeader)?,
    )?;
    if header.bound == 0 {
        return Err(KenlmError::EmptyModel);
    }
    let words = header.bound as usize;
    check_strings(&bytes, layout.vocab_string_offset, &metadata, words)?;
    let table_range = vocab_range.start + PROBING_VOCAB_HEADER_SIZE..vocab_range.end;
    let buckets = Buckets::new(table_range.len(), PROBING_VOCAB_ENTRY_SIZE)?;
    let vocab = Vocabulary::from_binary(
        bytes.clone(),
        table_range,
        BinaryVocabulary::Probing(buckets),
        words,
    );
    let middle_size = probing_middle_entry_size(metadata.model_type)?;
    let middle = layout
        .middle_table_offsets
        .iter()
        .map(|table| HashedTable::new(*table, middle_size))
        .collect::<Result<_>>()?;
    let longest = layout
        .longest_table_offset
        .map(|table| HashedTable::new(table, PROBING_LONGEST_ENTRY_SIZE))
        .transpose()?;
    let mut model = binary_model(path, &metadata, vocab, config);
    model.probing = Some(ProbingBinary {
        bytes,
        unigrams: layout.unigram_offset..layout.unigram_offset + layout.unigram_size,
        middle,
        longest,
        rest: metadata.model_type == ModelType::RestProbing,
    });
    Ok(model)
}

fn load_trie_binary(path: &Path, metadata: BinaryMetadata, config: &Config) -> Result<Model> {
    if !matches!(
        metadata.model_type,
        ModelType::Trie | ModelType::QuantTrie | ModelType::ArrayTrie | ModelType::QuantArrayTrie
    ) {
        return Err(KenlmError::BinaryNotImplemented);
    }
    let layout = trie_binary_layout(path)?.ok_or(KenlmError::InvalidBinaryHeader)?;
    let bytes = ModelBytes::load(File::open(path)?, config.load_method)?;
    let words = metadata.counts[0] as usize;
    check_strings(&bytes, layout.vocab_string_offset, &metadata, words)?;
    if metadata.counts[0] == 0 {
        return Err(KenlmError::EmptyModel);
    }
    let vocab = Vocabulary::from_binary(
        bytes.clone(),
        layout.vocab_offset..layout.vocab_offset + layout.vocab_size,
        BinaryVocabulary::Sorted,
        words,
    );
    let mut model = binary_model(path, &metadata, vocab, config);
    model.trie = Some(TrieBinary::new(bytes, &layout, &metadata)?);
    Ok(model)
}

fn check_strings(
    bytes: &[u8],
    offset: usize,
    metadata: &BinaryMetadata,
    words: usize,
) -> Result<()> {
    // The file may have been replaced since its header was read.
    let strings = bytes.get(offset..).ok_or(KenlmError::InvalidBinaryHeader)?;
    if metadata.has_vocabulary {
        check_vocab_strings(strings, words)?;
    }
    Ok(())
}

/// Common part of all models that score from a KenLM binary file.
fn binary_model(
    path: &Path,
    metadata: &BinaryMetadata,
    vocab: Vocabulary,
    config: &Config,
) -> Model {
    log::info!(
        "loaded KenLM {:?} binary from {}: order={} counts={:?} vocabulary={}",
        metadata.model_type,
        path.display(),
        metadata.order,
        metadata.counts,
        vocab.len()
    );
    Model {
        order: metadata.order,
        ngrams: NGramTables::default(),
        vocab,
        has_unk: true,
        unknown_missing_logprob: config.unknown_missing_logprob,
        probing: None,
        trie: None,
    }
}
