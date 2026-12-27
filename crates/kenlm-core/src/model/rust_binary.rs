//! Rust-native model cache.
//!
//! Version 2 ends with a checksum over everything before it. Version 1 is the
//! same without the checksum and can still be read.

use std::fs::File;
use std::hash::Hasher;
use std::io::{self, Write};
use std::path::Path;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::shared::{
    RUST_BINARY_MAGIC, RUST_BINARY_MAGIC_V1, read_f32, read_u32, read_u64,
};
use crate::model::config::{Config, LoadMethod};
use crate::model::entry::{Entry, FnvHasher};
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;
use crate::model::ngram_table::NGramTablesBuilder;
use crate::model::save::write_model_file;
use crate::model::vocabulary::{UNK, Vocabulary};

/// Limit of the KenLM formats, too. Memory is reserved for every order, so a
/// corrupt one must not be believed.
const MAX_ORDER: usize = u8::MAX as usize;

impl Model {
    /// Loads a file written by [`write_rust_binary`](Self::write_rust_binary).
    ///
    /// # Errors
    ///
    /// Fails if the file is damaged or in another format.
    pub fn load_rust_binary<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::load_rust_binary_with_config(path, &Config::default())
    }

    /// Like [`load_rust_binary`](Self::load_rust_binary) with options.
    ///
    /// # Errors
    ///
    /// See [`load_rust_binary`](Self::load_rust_binary).
    pub fn load_rust_binary_with_config<P: AsRef<Path>>(path: P, config: &Config) -> Result<Self> {
        let path = path.as_ref();
        // Everything is copied out of the file, so there is no use in mapping.
        let bytes = ModelBytes::load(File::open(path)?, LoadMethod::Read)?;
        let model = parse(&bytes, config).ok_or(KenlmError::InvalidRustBinary)?;
        if model.vocab.is_empty() {
            return Err(KenlmError::EmptyModel);
        }
        log::info!(
            "loaded Rust binary model from {}: order={} ngrams={} vocabulary={}",
            path.display(),
            model.order,
            model.ngrams.len(),
            model.vocab.len()
        );
        Ok(model)
    }

    /// Writes a cache that only this crate can read.
    ///
    /// Unlike the KenLM formats it keeps all n-grams, so the loaded model can still
    /// be converted, and it has a checksum. It is neither compact nor mapped.
    ///
    /// # Errors
    ///
    /// Fails if writing fails or the model comes from a KenLM binary file.
    pub fn write_rust_binary<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        if self.order > MAX_ORDER {
            return Err(KenlmError::UnsupportedBinaryLayout(format!(
                "order {} exceeds the maximum of {MAX_ORDER}",
                self.order
            )));
        }
        let entries = self.ngrams()?;
        write_model_file(path, |file| {
            let mut writer = ChecksumWriter {
                inner: file,
                hasher: FnvHasher::default(),
            };
            writer.write_all(RUST_BINARY_MAGIC)?;
            writer.write_all(&(self.order as u32).to_le_bytes())?;
            writer.write_all(&(entries.len() as u64).to_le_bytes())?;
            let vocab_entries = self.vocab.sorted_indices();
            writer.write_all(&(vocab_entries.len() as u64).to_le_bytes())?;
            for (word, index) in vocab_entries {
                writer.write_all(&index.to_le_bytes())?;
                write_word(&mut writer, word)?;
            }
            for entry in &entries {
                writer.write_all(&(entry.words.len() as u32).to_le_bytes())?;
                for word in &entry.words {
                    write_word(&mut writer, word)?;
                }
                writer.write_all(&entry.log_prob.to_le_bytes())?;
                writer.write_all(&[u8::from(entry.backoff.is_some())])?;
                if let Some(backoff) = entry.backoff {
                    writer.write_all(&backoff.to_le_bytes())?;
                }
            }
            let checksum = writer.hasher.finish();
            writer.inner.write_all(&checksum.to_le_bytes())
        })?;
        log::info!(
            "wrote Rust binary model to {}: order={} ngrams={} vocabulary={}",
            path.display(),
            self.order,
            entries.len(),
            self.vocab.len()
        );
        Ok(())
    }
}

struct ChecksumWriter<W> {
    inner: W,
    hasher: FnvHasher,
}

impl<W: Write> Write for ChecksumWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.hasher.write(&bytes[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn write_word(writer: &mut impl Write, word: &str) -> io::Result<()> {
    writer.write_all(&(word.len() as u32).to_le_bytes())?;
    writer.write_all(word.as_bytes())
}

/// Reads fields from untrusted bytes; `None` means the file is invalid.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let (field, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(field)
    }

    fn u32(&mut self) -> Option<u32> {
        read_u32(self.take(4)?, 0)
    }

    fn u64(&mut self) -> Option<u64> {
        read_u64(self.take(8)?, 0)
    }

    fn f32(&mut self) -> Option<f32> {
        read_f32(self.take(4)?, 0)
    }

    fn word(&mut self) -> Option<&'a str> {
        let len = self.u32()? as usize;
        let word = std::str::from_utf8(self.take(len)?).ok()?;
        (!word.is_empty()).then_some(word)
    }

    /// A count of records that take at least `min_size` bytes each. Bounding
    /// it by the file size keeps corrupt counts from reserving memory.
    fn count(&mut self, min_size: usize) -> Option<usize> {
        let count = usize::try_from(self.u64()?).ok()?;
        (count <= self.0.len() / min_size).then_some(count)
    }
}

fn parse(bytes: &[u8], config: &Config) -> Option<Model> {
    let body = if bytes.starts_with(RUST_BINARY_MAGIC) {
        let (body, checksum) = bytes.split_last_chunk::<8>()?;
        let mut hasher = FnvHasher::default();
        hasher.write(body);
        if hasher.finish() != u64::from_le_bytes(*checksum) {
            return None;
        }
        body.strip_prefix(RUST_BINARY_MAGIC)?
    } else {
        bytes.strip_prefix(RUST_BINARY_MAGIC_V1)?
    };
    let mut fields = Fields(body);
    let order = fields.u32()? as usize;
    // Length, one word, probability and the backoff flag.
    let count = fields.count(4 + 5 + 4 + 1)?;
    let vocab_count = fields.count(4 + 5)?;
    if order == 0 || order > MAX_ORDER {
        return None;
    }

    // Words are numbered from 1, `<unk>` is 0.
    let mut words = vec![None; vocab_count + 1];
    for _ in 0..vocab_count {
        let index = fields.u32()?;
        let word = fields.word()?;
        if (index == 0) != (word == UNK) {
            return None;
        }
        let slot = words.get_mut(index as usize)?;
        if slot.replace(word).is_some() {
            return None;
        }
    }
    let has_unk = words[0].is_some();
    if has_unk {
        // The last id is free then.
        if words.pop()?.is_some() {
            return None;
        }
    }
    let mut ngrams = NGramTablesBuilder::new();
    for (index, word) in words.iter().enumerate().skip(1) {
        // Another id means that the word occurred before.
        if ngrams.word_id((*word)?)? as usize != index {
            return None;
        }
    }

    let mut ids = Vec::new();
    for _ in 0..count {
        let len = fields.u32()? as usize;
        if len == 0 || len > order {
            return None;
        }
        ids.clear();
        for _ in 0..len {
            ids.push(ngrams.word_id(fields.word()?)?);
        }
        let prob = fields.f32()?;
        let backoff = match fields.take(1)? {
            [0] => None,
            [1] => Some(fields.f32()?),
            _ => return None,
        };
        ngrams.push(&ids, Entry::new(prob, backoff))?;
    }
    let known_words = u32::try_from(words.len()).ok()?;
    let finished = ngrams.finish_numbered(known_words, has_unk);
    let ngrams = finished.tables;
    let first = u32::from(!has_unk);
    let has_unigrams = (first..known_words).all(|id| ngrams.get(&[id]).is_some());
    if !fields.0.is_empty() || finished.repeated || !has_unigrams {
        return None;
    }

    Some(Model {
        order,
        ngrams,
        has_unk,
        vocab: Vocabulary::from_ids(finished.vocabulary),
        unknown_missing_logprob: config.unknown_missing_logprob,
        probing: None,
        trie: None,
    })
}
