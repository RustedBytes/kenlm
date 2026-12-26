//! Rust-native model cache.
//!
//! Version 2 ends with a checksum over everything before it. Version 1 is the
//! same without the checksum and can still be read.

use std::collections::HashSet;
use std::fs::File;
use std::hash::Hasher;
use std::io::{self, Write};
use std::path::Path;

use crate::model::binary::bytes::ModelBytes;
use crate::model::binary::shared::{
    RUST_BINARY_MAGIC, RUST_BINARY_MAGIC_V1, read_f32, read_u32, read_u64,
};
use crate::model::config::{Config, LoadMethod};
use crate::model::entry::{Entry, FastHashMap, FnvHasher, build_entry_ids_by_order};
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;
use crate::model::save::write_model_file;
use crate::model::vocabulary::Vocabulary;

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
            model.entries.len(),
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
        let entries = self.ngrams();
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

    fn word(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let word = std::str::from_utf8(self.take(len)?).ok()?;
        (!word.is_empty()).then(|| word.to_owned())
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

    let mut vocab_entries = Vec::with_capacity(vocab_count);
    let mut vocab_words = HashSet::with_capacity(vocab_count);
    let mut vocab_indices = HashSet::with_capacity(vocab_count);
    for _ in 0..vocab_count {
        let index = fields.u32()?;
        let word = fields.word()?;
        if !vocab_words.insert(word.clone()) || !vocab_indices.insert(index) {
            return None;
        }
        vocab_entries.push((index, word));
    }

    let mut entries = FastHashMap::default();
    for _ in 0..count {
        let len = fields.u32()? as usize;
        if len == 0 || len > order {
            return None;
        }
        let words = (0..len)
            .map(|_| fields.word())
            .collect::<Option<Vec<_>>>()?;
        let prob = fields.f32()?;
        let backoff = match fields.take(1)? {
            [0] => None,
            [1] => Some(fields.f32()?),
            _ => return None,
        };
        if entries.insert(words, Entry { prob, backoff }).is_some() {
            return None;
        }
    }
    let has_unigram = |word: &String| entries.contains_key(std::slice::from_ref(word));
    if !fields.0.is_empty() || !vocab_words.iter().all(has_unigram) {
        return None;
    }

    let vocab = Vocabulary::from_index_entries(vocab_entries);
    Some(Model {
        order,
        entry_ids_by_order: build_entry_ids_by_order(&entries, &vocab),
        entries,
        has_unk: vocab.contains("<unk>"),
        vocab,
        unknown_missing_logprob: config.unknown_missing_logprob,
        probing: None,
        trie: None,
    })
}
