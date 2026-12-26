use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::model::binary::probing_write::{
    build_probing_binary, build_rest_probing_binary, build_rest_probing_binary_with_lower,
};
use crate::model::binary::trie_write::{QuantBits, TrieWriteOptions, build_trie_binary};
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;

impl Model {
    /// Fails for models loaded from KenLM binary files, which hold hashes
    /// instead of n-grams and cannot be converted.
    pub(crate) fn require_entries(&self) -> Result<()> {
        if self.probing.is_some() || self.trie.is_some() {
            return Err(KenlmError::UnsupportedBinaryLayout(
                "a KenLM binary model cannot be converted; start from its ARPA file".to_owned(),
            ));
        }
        Ok(())
    }

    /// Writes a KenLM trie, which needs less memory than hash tables but is slower.
    ///
    /// The model must have at least bigrams.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_trie_binary<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.write_kenlm_trie_binary_with_options(path, true)
    }

    /// Like [`write_kenlm_trie_binary`](Self::write_kenlm_trie_binary) with more options.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_trie_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_trie_binary(self, TrieWriteOptions::default(), include_vocab)?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote KenLM trie binary to {}: bytes={} include_vocab={}",
            path.display(),
            bytes,
            include_vocab
        );
        Ok(())
    }

    /// Writes a trie with quantized scores, which are smaller but less exact.
    ///
    /// `prob_bits` and `backoff_bits` give the size of quantized probabilities and
    /// backoffs, from 1 to 16.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_quant_trie_binary<P: AsRef<Path>>(
        &self,
        path: P,
        prob_bits: u8,
        backoff_bits: u8,
    ) -> Result<()> {
        self.write_kenlm_quant_trie_binary_with_options(path, prob_bits, backoff_bits, true)
    }

    /// Like [`write_kenlm_quant_trie_binary`](Self::write_kenlm_quant_trie_binary) with more options.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_quant_trie_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        prob_bits: u8,
        backoff_bits: u8,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_trie_binary(
            self,
            TrieWriteOptions {
                quant: Some(QuantBits {
                    prob: prob_bits,
                    backoff: backoff_bits,
                }),
                pointer_bits: None,
            },
            include_vocab,
        )?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote quantized KenLM trie binary to {}: bytes={} prob_bits={} backoff_bits={} include_vocab={}",
            path.display(),
            bytes,
            prob_bits,
            backoff_bits,
            include_vocab
        );
        Ok(())
    }

    /// Writes a trie with compressed pointers.
    ///
    /// `pointer_bits` is the maximum number of leading bits to cut from each
    /// pointer. Larger values save more memory and never cost accuracy.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_array_trie_binary<P: AsRef<Path>>(
        &self,
        path: P,
        pointer_bits: u8,
    ) -> Result<()> {
        self.write_kenlm_array_trie_binary_with_options(path, pointer_bits, true)
    }

    /// Like [`write_kenlm_array_trie_binary`](Self::write_kenlm_array_trie_binary) with more options.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_array_trie_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        pointer_bits: u8,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_trie_binary(
            self,
            TrieWriteOptions {
                quant: None,
                pointer_bits: Some(pointer_bits),
            },
            include_vocab,
        )?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote array-compressed KenLM trie binary to {}: bytes={} pointer_bits={} include_vocab={}",
            path.display(),
            bytes,
            pointer_bits,
            include_vocab
        );
        Ok(())
    }

    /// Writes a trie with quantized scores and compressed pointers, the smallest
    /// format.
    ///
    /// `prob_bits` and `backoff_bits` give the size of quantized probabilities and
    /// backoffs, from 1 to 16.
    /// `pointer_bits` is the maximum number of leading bits to cut from each
    /// pointer. Larger values save more memory and never cost accuracy.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_quant_array_trie_binary<P: AsRef<Path>>(
        &self,
        path: P,
        prob_bits: u8,
        backoff_bits: u8,
        pointer_bits: u8,
    ) -> Result<()> {
        self.write_kenlm_quant_array_trie_binary_with_options(
            path,
            prob_bits,
            backoff_bits,
            pointer_bits,
            true,
        )
    }

    /// Like [`write_kenlm_quant_array_trie_binary`](Self::write_kenlm_quant_array_trie_binary) with more options.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_quant_array_trie_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        prob_bits: u8,
        backoff_bits: u8,
        pointer_bits: u8,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_trie_binary(
            self,
            TrieWriteOptions {
                quant: Some(QuantBits {
                    prob: prob_bits,
                    backoff: backoff_bits,
                }),
                pointer_bits: Some(pointer_bits),
            },
            include_vocab,
        )?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote quantized array-compressed KenLM trie binary to {}: bytes={} prob_bits={} backoff_bits={} pointer_bits={} include_vocab={}",
            path.display(),
            bytes,
            prob_bits,
            backoff_bits,
            pointer_bits,
            include_vocab
        );
        Ok(())
    }

    /// Writes KenLM hash tables, the fastest format.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_probing_binary<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.write_kenlm_probing_binary_with_options(path, 1.5, true)
    }

    /// Like [`write_kenlm_probing_binary`](Self::write_kenlm_probing_binary) with more options.
    ///
    /// `probing_multiplier` is the size of the hash tables relative to their
    /// contents. It must be at least 1; 1.5 is the default.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_probing_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        probing_multiplier: f32,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_probing_binary(self, probing_multiplier, include_vocab)?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote KenLM probing binary to {}: bytes={} probing_multiplier={} include_vocab={}",
            path.display(),
            bytes,
            probing_multiplier,
            include_vocab
        );
        Ok(())
    }

    /// Writes hash tables with rest costs, which decoders use as estimates for
    /// phrases without left context.
    ///
    /// The rest cost of an n-gram is the highest probability of the n-grams that
    /// extend it to the left. Rest costs do not change scores.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_rest_probing_binary<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        self.write_kenlm_rest_probing_binary_with_options(path, 1.5, true)
    }

    /// Like [`write_kenlm_rest_probing_binary`](Self::write_kenlm_rest_probing_binary) with more options.
    ///
    /// `probing_multiplier` is the size of the hash tables relative to their
    /// contents. It must be at least 1; 1.5 is the default.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_rest_probing_binary_with_options<P: AsRef<Path>>(
        &self,
        path: P,
        probing_multiplier: f32,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_rest_probing_binary(self, probing_multiplier, include_vocab)?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote KenLM REST probing binary to {}: bytes={} probing_multiplier={} include_vocab={}",
            path.display(),
            bytes,
            probing_multiplier,
            include_vocab
        );
        Ok(())
    }

    /// Writes hash tables with rest costs from separately estimated models.
    ///
    /// `lower_models` are models of the orders 1, 2 and so on up to one less than
    /// the order of this model.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_rest_probing_binary_with_lower<P: AsRef<Path>>(
        &self,
        path: P,
        lower_models: &[Model],
    ) -> Result<()> {
        self.write_kenlm_rest_probing_binary_with_lower_options(path, lower_models, 1.5, true)
    }

    /// Like [`write_kenlm_rest_probing_binary_with_lower`](Self::write_kenlm_rest_probing_binary_with_lower) with more options.
    ///
    /// `probing_multiplier` is the size of the hash tables relative to their
    /// contents. It must be at least 1; 1.5 is the default.
    ///
    /// `include_vocab` stores the words after the tables. Scoring does not need
    /// them.
    ///
    /// # Errors
    ///
    /// Fails if writing fails, if the model comes from a KenLM binary file or if
    /// it does not fit the format.
    pub fn write_kenlm_rest_probing_binary_with_lower_options<P: AsRef<Path>>(
        &self,
        path: P,
        lower_models: &[Model],
        probing_multiplier: f32,
        include_vocab: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        self.require_entries()?;
        let binary = build_rest_probing_binary_with_lower(
            self,
            probing_multiplier,
            lower_models,
            include_vocab,
        )?;
        let bytes = binary.len();
        write_model_file(path, |file| file.write_all(&binary))?;
        log::info!(
            "wrote KenLM REST probing binary to {}: bytes={} lower_models={} probing_multiplier={} include_vocab={}",
            path.display(),
            bytes,
            lower_models.len(),
            probing_multiplier,
            include_vocab
        );
        Ok(())
    }
}

/// Writes a model so that `path` never holds a partial file.
///
/// The data goes to a temporary neighbour that replaces `path` at the end.
/// Processes that have the old file mapped keep seeing the old model.
pub(crate) fn write_model_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> Result<()> {
    // Replace the target of a symbolic link, not the link.
    let target = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let existing = fs::metadata(&target).ok();
    if existing
        .as_ref()
        .is_some_and(|metadata| !metadata.is_file())
    {
        // Devices and pipes cannot be replaced.
        let mut writer = BufWriter::new(File::create(&target)?);
        write(&mut writer)?;
        return Ok(writer.flush()?);
    }

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let mut temporary = OsString::from(&target);
    temporary.push(format!(
        ".tmp.{}.{}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let result = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .and_then(|file| {
            if let Some(metadata) = &existing {
                file.set_permissions(metadata.permissions())?;
            }
            let mut writer = BufWriter::new(file);
            write(&mut writer)?;
            writer.into_inner()?.sync_all()?;
            fs::rename(&temporary, &target)
        });
    if let Err(error) = result {
        // Leave a file alone that some other process created.
        if error.kind() != io::ErrorKind::AlreadyExists {
            let _ = fs::remove_file(&temporary);
        }
        return Err(error.into());
    }
    Ok(())
}
