use std::fs;
use std::io::Write;
use std::path::Path;

use crate::model::arpa_stream::ArpaStream;
use crate::model::binary::metadata::{is_rust_binary, recognize_binary};
use crate::model::binary::probing_write::stream_probing_binary;
use crate::model::binary::trie_write::{QuantBits, TrieWriteOptions, stream_trie_binary};
use crate::model::config::Config;
use crate::model::error::Result;
use crate::model::language_model::Model;
use crate::model::save::write_model_file;

/// The KenLM binary files that [`convert_model`] writes.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum BinaryFormat {
    /// Hash tables, which are the fastest.
    Probing {
        /// Size of the tables relative to their contents. KenLM uses 1.5.
        multiplier: f32,
    },
    /// A trie, which is smaller.
    Trie {
        /// Bits of quantized probabilities and of quantized backoffs.
        quantization: Option<(u8, u8)>,
        /// Compresses pointers by cutting off at most this many bits.
        pointer_bits: Option<u8>,
    },
}

/// Converts an ARPA file to a KenLM binary file.
///
/// The result is the same as that of [`Model::load_with_config`] followed by one
/// of the `write_kenlm_...` methods. This needs much less memory, because it
/// writes n-grams to their places in the result while reading them. Unusual ARPA
/// files, for example with repeated n-grams, take the longer way.
///
/// `include_vocab` stores the words. Scoring does not need them.
///
/// # Errors
///
/// Fails if reading or writing fails, if the input is not a valid ARPA file or if
/// it does not fit the format.
///
/// ```no_run
/// use kenlm_core::{BinaryFormat, Config, convert_model};
///
/// let format = BinaryFormat::Probing { multiplier: 1.5 };
/// convert_model("model.arpa", "model.bin", format, true, &Config::default())?;
/// # Ok::<_, kenlm_core::KenlmError>(())
/// ```
pub fn convert_model<P: AsRef<Path>, Q: AsRef<Path>>(
    input: P,
    output: Q,
    format: BinaryFormat,
    include_vocab: bool,
    config: &Config,
) -> Result<()> {
    let (input, output) = (input.as_ref(), output.as_ref());
    // Pipes cannot be read twice.
    if fs::metadata(input)?.is_file() && !is_rust_binary(input)? && !recognize_binary(input)? {
        match stream(input, format, include_vocab, config) {
            Ok(bytes) => {
                write_model_file(output, |file| file.write_all(&bytes))?;
                log::info!(
                    "converted {} to {}: format={format:?} bytes={} include_vocab={include_vocab}",
                    input.display(),
                    output.display(),
                    bytes.len()
                );
                return Ok(());
            }
            // Loading the model works, or reports what is wrong.
            Err(error) => log::debug!("loading {} as a model: {error}", input.display()),
        }
    }

    let model = Model::load_with_config(input, config)?;
    match format {
        BinaryFormat::Probing { multiplier } => {
            model.write_kenlm_probing_binary_with_options(output, multiplier, include_vocab)
        }
        BinaryFormat::Trie {
            quantization,
            pointer_bits,
        } => match (quantization, pointer_bits) {
            (Some((prob, backoff)), Some(pointer)) => model
                .write_kenlm_quant_array_trie_binary_with_options(
                    output,
                    prob,
                    backoff,
                    pointer,
                    include_vocab,
                ),
            (Some((prob, backoff)), None) => model.write_kenlm_quant_trie_binary_with_options(
                output,
                prob,
                backoff,
                include_vocab,
            ),
            (None, Some(pointer)) => {
                model.write_kenlm_array_trie_binary_with_options(output, pointer, include_vocab)
            }
            (None, None) => model.write_kenlm_trie_binary_with_options(output, include_vocab),
        },
    }
}

fn stream(
    input: &Path,
    format: BinaryFormat,
    include_vocab: bool,
    config: &Config,
) -> Result<Vec<u8>> {
    let (mut stream, unigrams) = ArpaStream::open(input, config.unknown_missing_logprob)?;
    let bytes = match format {
        BinaryFormat::Probing { multiplier } => {
            stream_probing_binary(&mut stream, &unigrams, multiplier, include_vocab)?
        }
        BinaryFormat::Trie {
            quantization,
            pointer_bits,
        } => {
            let options = TrieWriteOptions {
                quant: quantization.map(|(prob, backoff)| QuantBits { prob, backoff }),
                pointer_bits,
            };
            stream_trie_binary(&mut stream, &unigrams, options, include_vocab)?
        }
    };
    stream.finish()?;
    Ok(bytes)
}
