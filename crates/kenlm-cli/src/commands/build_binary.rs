use std::{fs, io};

use clap::{Parser, ValueEnum};
use kenlm_core::format::{
    ModelType, is_rust_binary, probing_binary_layout, read_binary_metadata, trie_binary_layout,
};
use kenlm_core::{BinaryFormat, Config, KenlmError, Model, convert_model};

use crate::commands::shared::{parse_args, parse_lmplz_size, usage_error};

/// Convert a language model to a binary file, or describe a model
#[derive(Debug, Parser)]
#[command(
    name = "build_binary",
    version,
    override_usage = "build_binary [OPTIONS] [TYPE] INPUT OUTPUT\n       build_binary MODEL"
)]
struct BuildBinaryArgs {
    /// Quantize probabilities to this many bits; for trie
    #[arg(short = 'q', value_name = "BITS")]
    prob_bits: Option<u8>,
    /// Quantize backoffs to this many bits [default: as -q]
    #[arg(short = 'b', value_name = "BITS", requires = "prob_bits")]
    backoff_bits: Option<u8>,
    /// Compress pointers by cutting off at most this many bits; for trie
    #[arg(short = 'a', value_name = "BITS")]
    pointer_bits: Option<u8>,
    /// Log10 probability of <unk> if the model has none
    #[arg(
        short = 'u',
        value_name = "LOG10",
        default_value_t = Config::default().unknown_missing_logprob,
        value_parser = finite_number,
        allow_hyphen_values = true
    )]
    unknown_logprob: f32,
    /// Size of hash tables relative to their contents; for probing
    #[arg(
        short = 'p',
        value_name = "MULTIPLIER",
        default_value = "1.5",
        value_parser = probing_multiplier
    )]
    probing_multiplier: f32,
    /// Models of lower orders for rest costs, separated by spaces; for probing
    #[arg(short = 'r', value_name = "\"LOWER1 LOWER2 ...\"", value_parser = lower_models)]
    rest_lower_files: Option<LowerModels>,
    /// Do not store the words
    #[arg(short = 'v')]
    omit_vocab: bool,
    /// Accepted for compatibility
    #[arg(short = 's')]
    sorted: bool,
    /// Accepted for compatibility
    #[arg(short = 'i')]
    positive_log_probability: bool,
    /// Accepted for compatibility
    #[arg(short = 'w', value_name = "METHOD", value_parser = ["mmap", "after"])]
    write_method: Option<String>,
    /// Accepted for compatibility
    #[arg(short = 'T', short_alias = 't', value_name = "PREFIX")]
    temp_prefix: Option<String>,
    /// Accepted for compatibility
    #[arg(short = 'S', value_name = "SIZE", value_parser = parse_lmplz_size)]
    memory: Option<usize>,
    /// Accepted for compatibility
    #[arg(short = 'm', value_name = "MEGABYTES")]
    memory_mb: Option<usize>,
    /// Type of the output, the model and the output file
    ///
    /// The type is probing (fastest, the default), rest_probing, trie (smallest)
    /// or rust (a cache for this implementation only). A model alone is described.
    #[arg(value_name = "[TYPE] INPUT OUTPUT", required = true, num_args = 1..=3)]
    files: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
#[value(rename_all = "snake_case")]
enum BuildBinaryKind {
    #[value(alias = "rust_cache")]
    Rust,
    Probing,
    RestProbing,
    Trie,
}

/// The files of `-r`, which are one value.
#[derive(Clone, Debug)]
struct LowerModels(Vec<String>);

fn lower_models(raw: &str) -> Result<LowerModels, &'static str> {
    let files = raw
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    if files.is_empty() {
        return Err("expected at least one lower-order model file");
    }
    Ok(LowerModels(files))
}

fn finite_number(raw: &str) -> Result<f32, &'static str> {
    match raw.parse::<f32>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err("must be a finite number"),
    }
}

fn probing_multiplier(raw: &str) -> Result<f32, &'static str> {
    match finite_number(raw) {
        Ok(value) if value > 1.0 => Ok(value),
        _ => Err("must be greater than 1.0"),
    }
}

pub fn build_binary_main(args: impl IntoIterator<Item = String>) -> i32 {
    let (program, args) = match parse_args::<BuildBinaryArgs>(args, "build_binary") {
        Ok(parsed) => parsed,
        Err(status) => return status,
    };
    let (kind, input, output) = match args.files.as_slice() {
        [model] if args.rest_lower_files.is_some() => {
            return usage_error::<BuildBinaryArgs>(format!("-r needs an output besides {model}"));
        }
        [model] => return inspect_build_binary_input(&program, model),
        [input, output] => (BuildBinaryKind::Probing, input, output),
        [kind, input, output] => match BuildBinaryKind::from_str(kind, false) {
            Ok(kind) => (kind, input, output),
            Err(_) => {
                return usage_error::<BuildBinaryArgs>(format!("unknown model type {kind:?}"));
            }
        },
        _ => return usage_error::<BuildBinaryArgs>("expected input and output files"),
    };
    let options = BuildBinaryOptions {
        config: Config {
            unknown_missing_logprob: args.unknown_logprob,
            ..Config::default()
        },
        include_vocab: !args.omit_vocab,
        probing_multiplier: args.probing_multiplier,
        rest_lower_files: args.rest_lower_files.map(|files| files.0),
        prob_bits: args.prob_bits,
        backoff_bits: args.backoff_bits.or(args.prob_bits),
        pointer_bits: args.pointer_bits,
    };
    build_binary_write(&program, kind, input, output, &options)
}

#[derive(Clone, Debug)]
struct BuildBinaryOptions {
    config: Config,
    include_vocab: bool,
    probing_multiplier: f32,
    rest_lower_files: Option<Vec<String>>,
    prob_bits: Option<u8>,
    backoff_bits: Option<u8>,
    pointer_bits: Option<u8>,
}

fn build_binary_write(
    program: &str,
    kind: BuildBinaryKind,
    input: &str,
    output: &str,
    options: &BuildBinaryOptions,
) -> i32 {
    log::info!(
        "starting build_binary: kind={:?} input={} output={} include_vocab={} probing_multiplier={}",
        kind,
        input,
        output,
        options.include_vocab,
        options.probing_multiplier
    );
    if matches!(kind, BuildBinaryKind::Rust) {
        if options.rest_lower_files.is_some() {
            eprintln!("{program}: REST_LOWER is only supported for probing output");
            return 1;
        }
        if options.prob_bits.is_some()
            || options.backoff_bits.is_some()
            || options.pointer_bits.is_some()
        {
            eprintln!("{program}: Rust cache output does not support KenLM trie options");
            return 1;
        }
    }
    if matches!(
        kind,
        BuildBinaryKind::Probing | BuildBinaryKind::RestProbing
    ) && (options.prob_bits.is_some()
        || options.backoff_bits.is_some()
        || options.pointer_bits.is_some())
    {
        eprintln!(
            "{program}: quantization and array compression are only implemented for trie output"
        );
        return 1;
    }
    if matches!(kind, BuildBinaryKind::Trie) && options.rest_lower_files.is_some() {
        eprintln!("{program}: REST_LOWER is only supported for probing output");
        return 1;
    }

    let format = match kind {
        BuildBinaryKind::Probing if options.rest_lower_files.is_none() => {
            Some(BinaryFormat::Probing {
                multiplier: options.probing_multiplier,
            })
        }
        BuildBinaryKind::Trie => Some(BinaryFormat::Trie {
            quantization: options
                .prob_bits
                .map(|bits| (bits, options.backoff_bits.unwrap_or(bits))),
            pointer_bits: options.pointer_bits,
        }),
        _ => None,
    };
    if let Some(format) = format {
        let result = convert_model(
            input,
            output,
            format,
            options.include_vocab,
            &options.config,
        );
        if let Err(err) = result {
            if is_input_error(&err, input) {
                eprintln!("{program}: failed to load {input}: {err}");
            } else {
                eprintln!("{program}: failed to write {output}: {err}");
            }
            return 1;
        }
        log::info!("finished build_binary: output={output}");
        return 0;
    }

    let model = match Model::load_with_config(input, &options.config) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: failed to load {input}: {err}");
            return 1;
        }
    };
    let write_result = if matches!(kind, BuildBinaryKind::Rust) {
        model.write_rust_binary(output)
    } else if let Some(rest_lower_files) = &options.rest_lower_files {
        let lower_models = match load_rest_lower_models(program, rest_lower_files) {
            Ok(models) => models,
            Err(code) => return code,
        };
        model.write_kenlm_rest_probing_binary_with_lower_options(
            output,
            &lower_models,
            options.probing_multiplier,
            options.include_vocab,
        )
    } else {
        model.write_kenlm_rest_probing_binary_with_options(
            output,
            options.probing_multiplier,
            options.include_vocab,
        )
    };
    if let Err(err) = write_result {
        eprintln!("{program}: failed to write {output}: {err}");
        return 1;
    }
    log::info!("finished build_binary: output={output}");
    0
}

/// Whether the input is to blame for a failed conversion.
fn is_input_error(error: &KenlmError, input: &str) -> bool {
    match error {
        KenlmError::InvalidArpa { .. }
        | KenlmError::EmptyModel
        | KenlmError::UnsupportedCompressedArpa { .. }
        | KenlmError::InvalidRustBinary => true,
        KenlmError::InvalidBinaryHeader => !matches!(read_binary_metadata(input), Ok(None)),
        KenlmError::Io(error) => {
            matches!(
                error.kind(),
                io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            ) || fs::read_dir(input).is_ok()
                || fs::File::open(input).is_err()
        }
        _ => false,
    }
}

fn inspect_build_binary_input(program: &str, path: &str) -> i32 {
    log::info!("inspecting model input: path={path}");
    match is_rust_binary(path) {
        Ok(true) => match Model::load(path) {
            Ok(model) => {
                println!(
                    "rust binary cache: order={} ngrams={}",
                    model.order(),
                    model.ngrams().map_or(0, |ngrams| ngrams.len())
                );
                return 0;
            }
            Err(err) => {
                eprintln!("{program}: {err}");
                return 1;
            }
        },
        Ok(false) => {}
        Err(err) => {
            eprintln!("{program}: {err}");
            return 1;
        }
    }
    match read_binary_metadata(path) {
        Ok(Some(metadata)) => {
            println!(
                "binary model: type={:?} order={} has_vocabulary={} search_version={} counts={:?}",
                metadata.model_type,
                metadata.order,
                metadata.has_vocabulary,
                metadata.search_version,
                metadata.counts
            );
            if matches!(
                metadata.model_type,
                ModelType::Probing | ModelType::RestProbing
            ) {
                match probing_binary_layout(path) {
                    Ok(Some(layout)) => {
                        println!(
                            "probing layout: vocab_offset={} vocab_size={} search_offset={} search_size={} vocab_string_offset={}",
                            layout.vocab_offset,
                            layout.vocab_size,
                            layout.search_offset,
                            layout.search_size,
                            layout.vocab_string_offset
                        );
                    }
                    Ok(None) => {}
                    Err(err) => {
                        println!("probing layout: unavailable ({err})");
                    }
                }
            } else {
                match trie_binary_layout(path) {
                    Ok(Some(layout)) => {
                        println!(
                            "trie layout: vocab_offset={} vocab_size={} search_offset={} search_size={} vocab_string_offset={}",
                            layout.vocab_offset,
                            layout.vocab_size,
                            layout.search_offset,
                            layout.search_size,
                            layout.vocab_string_offset
                        );
                    }
                    Ok(None) => {}
                    Err(err) => {
                        println!("trie layout: unavailable ({err})");
                    }
                }
            }
            0
        }
        Ok(None) => match Model::load(path) {
            Ok(model) => {
                println!(
                    "arpa model: order={} ngrams={}",
                    model.order(),
                    model.ngrams().map_or(0, |ngrams| ngrams.len())
                );
                0
            }
            Err(err) => {
                eprintln!("{program}: {err}");
                1
            }
        },
        Err(err) => {
            eprintln!("{program}: {err}");
            1
        }
    }
}

fn load_rest_lower_models(program: &str, paths: &[String]) -> std::result::Result<Vec<Model>, i32> {
    log::info!("loading {} REST_LOWER model(s)", paths.len());
    let mut models = Vec::with_capacity(paths.len());
    for path in paths {
        match Model::load(path) {
            Ok(model) => models.push(model),
            Err(err) => {
                eprintln!("{program}: failed to load REST_LOWER model {path}: {err}");
                return Err(1);
            }
        }
    }
    Ok(models)
}
