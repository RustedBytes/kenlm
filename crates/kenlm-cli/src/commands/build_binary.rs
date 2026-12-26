use clap::{Arg, ArgAction, Command};
use kenlm_core::format::{
    ModelType, is_rust_binary, probing_binary_layout, read_binary_metadata, trie_binary_layout,
};
use kenlm_core::{Config, Model};

use crate::commands::shared::{parse_lmplz_size, string_values};

pub fn build_binary_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("build_binary", String::as_str);
    let invocation = match parse_build_binary_args(&args) {
        Ok(invocation) => invocation,
        Err(BuildBinaryParseError::Help) => {
            build_binary_usage(program);
            return 0;
        }
        Err(BuildBinaryParseError::Invalid(message)) => {
            eprintln!("{program}: {message}");
            build_binary_usage(program);
            return 2;
        }
    };

    match invocation {
        BuildBinaryInvocation::Inspect { path } => inspect_build_binary_input(program, &path),
        BuildBinaryInvocation::Build {
            kind,
            input,
            output,
            options,
        } => build_binary_write(program, kind, &input, &output, &options),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BuildBinaryKind {
    Rust,
    Probing,
    RestProbing,
    Trie,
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

impl Default for BuildBinaryOptions {
    fn default() -> Self {
        Self {
            config: Config::default(),
            include_vocab: true,
            probing_multiplier: 1.5,
            rest_lower_files: None,
            prob_bits: None,
            backoff_bits: None,
            pointer_bits: None,
        }
    }
}

#[derive(Debug)]
enum BuildBinaryInvocation {
    Inspect {
        path: String,
    },
    Build {
        kind: BuildBinaryKind,
        input: String,
        output: String,
        options: BuildBinaryOptions,
    },
}

#[derive(Debug)]
enum BuildBinaryParseError {
    Help,
    Invalid(String),
}

fn parse_build_binary_args(
    args: &[String],
) -> std::result::Result<BuildBinaryInvocation, BuildBinaryParseError> {
    let matches = Command::new("build_binary")
        .disable_help_flag(true)
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(Arg::new("prob-bits").short('q').num_args(1))
        .arg(Arg::new("backoff-bits").short('b').num_args(1))
        .arg(Arg::new("pointer-bits").short('a').num_args(1))
        .arg(
            Arg::new("unknown-logprob")
                .short('u')
                .num_args(1)
                .allow_hyphen_values(true),
        )
        .arg(Arg::new("probing-multiplier").short('p').num_args(1))
        .arg(Arg::new("rest-lower").short('r').num_args(1))
        .arg(Arg::new("omit-vocab").short('v').action(ArgAction::SetTrue))
        .arg(Arg::new("sorted").short('s').action(ArgAction::SetTrue))
        .arg(
            Arg::new("interpolate")
                .short('i')
                .action(ArgAction::SetTrue),
        )
        .arg(Arg::new("write-method").short('w').num_args(1))
        .arg(
            Arg::new("temp-prefix")
                .short('T')
                .short_alias('t')
                .num_args(1),
        )
        .arg(Arg::new("memory").short('S').num_args(1))
        .arg(Arg::new("memory-mb").short('m').num_args(1))
        .arg(Arg::new("positional").num_args(1..=3))
        .try_get_matches_from(args)
        .map_err(|err| {
            if err.kind() == clap::error::ErrorKind::DisplayHelp {
                BuildBinaryParseError::Help
            } else {
                BuildBinaryParseError::Invalid(err.to_string())
            }
        })?;
    if matches.get_flag("help") {
        return Err(BuildBinaryParseError::Help);
    }

    let mut options = BuildBinaryOptions::default();
    if let Some(raw) = matches.get_one::<String>("prob-bits") {
        let bits = parse_u8_option(raw, "-q expects an integer bit width")?;
        options.prob_bits = Some(bits);
        if matches.get_one::<String>("backoff-bits").is_none() {
            options.backoff_bits = Some(bits);
        }
    }
    if let Some(raw) = matches.get_one::<String>("backoff-bits") {
        options.backoff_bits = Some(parse_u8_option(raw, "-b expects an integer bit width")?);
    }
    if let Some(raw) = matches.get_one::<String>("pointer-bits") {
        options.pointer_bits = Some(parse_u8_option(
            raw,
            "-a expects an integer pointer bit width",
        )?);
    }
    if let Some(raw) = matches.get_one::<String>("unknown-logprob") {
        options.config.unknown_missing_logprob = raw
            .parse::<f32>()
            .map_err(|_| {
                BuildBinaryParseError::Invalid("-u expects a finite log10 probability".to_owned())
            })
            .and_then(|value| {
                if value.is_finite() {
                    Ok(value)
                } else {
                    invalid("-u expects a finite log10 probability")
                }
            })?;
    }
    if let Some(raw) = matches.get_one::<String>("probing-multiplier") {
        options.probing_multiplier = raw
            .parse::<f32>()
            .map_err(|_| {
                BuildBinaryParseError::Invalid(
                    "-p expects a probing multiplier greater than 1.0".to_owned(),
                )
            })
            .and_then(|value| {
                if value.is_finite() && value > 1.0 {
                    Ok(value)
                } else {
                    invalid("-p expects a probing multiplier greater than 1.0")
                }
            })?;
    }
    if let Some(raw_files) = matches.get_one::<String>("rest-lower") {
        let files = raw_files
            .split_whitespace()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        if files.is_empty() {
            return invalid("-r expects at least one lower-order model file");
        }
        options.rest_lower_files = Some(files);
    }
    if matches.get_flag("omit-vocab") {
        options.include_vocab = false;
    }
    if let Some(raw) = matches.get_one::<String>("write-method")
        && raw != "mmap"
        && raw != "after"
    {
        return invalid("-w expects mmap or after");
    }
    if let Some(raw) = matches.get_one::<String>("memory")
        && let Err(message) = parse_lmplz_size(raw)
    {
        return invalid(message);
    }
    if let Some(raw) = matches.get_one::<String>("memory-mb")
        && raw.parse::<usize>().is_err()
    {
        return invalid("-m expects a memory size in megabytes");
    }

    if options.prob_bits.is_none() && options.backoff_bits.is_some() {
        return invalid("backoff quantization (-b) requires probability quantization (-q)");
    }

    let mut positional = string_values(&matches, "positional");
    match positional.len() {
        1 => {
            if options.rest_lower_files.is_some() {
                return invalid("-r requires an output build command");
            }
            Ok(BuildBinaryInvocation::Inspect {
                path: positional.remove(0),
            })
        }
        2 => Ok(BuildBinaryInvocation::Build {
            kind: BuildBinaryKind::Probing,
            input: positional.remove(0),
            output: positional.remove(0),
            options,
        }),
        3 => {
            let kind = parse_build_binary_kind(&positional[0])?;
            positional.remove(0);
            Ok(BuildBinaryInvocation::Build {
                kind,
                input: positional.remove(0),
                output: positional.remove(0),
                options,
            })
        }
        _ => invalid("expected input/output paths"),
    }
}

fn invalid<T, S: Into<String>>(message: S) -> std::result::Result<T, BuildBinaryParseError> {
    Err(BuildBinaryParseError::Invalid(message.into()))
}

fn parse_u8_option(raw: &str, message: &str) -> std::result::Result<u8, BuildBinaryParseError> {
    raw.parse::<u8>()
        .map_err(|_| BuildBinaryParseError::Invalid(message.to_owned()))
}

fn parse_build_binary_kind(
    kind: &str,
) -> std::result::Result<BuildBinaryKind, BuildBinaryParseError> {
    match kind {
        "rust" | "rust_cache" => Ok(BuildBinaryKind::Rust),
        "probing" => Ok(BuildBinaryKind::Probing),
        "rest_probing" => Ok(BuildBinaryKind::RestProbing),
        "trie" => Ok(BuildBinaryKind::Trie),
        _ => invalid(format!("unknown model type {kind:?}")),
    }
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

    let model = match Model::load_with_config(input, &options.config) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: failed to load {input}: {err}");
            return 1;
        }
    };
    let write_result = match kind {
        BuildBinaryKind::Rust => model.write_rust_binary(output),
        BuildBinaryKind::Probing => {
            if let Some(rest_lower_files) = &options.rest_lower_files {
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
                model.write_kenlm_probing_binary_with_options(
                    output,
                    options.probing_multiplier,
                    options.include_vocab,
                )
            }
        }
        BuildBinaryKind::RestProbing => {
            if let Some(rest_lower_files) = &options.rest_lower_files {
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
            }
        }
        BuildBinaryKind::Trie => match (options.prob_bits, options.pointer_bits) {
            (Some(prob_bits), Some(pointer_bits)) => model
                .write_kenlm_quant_array_trie_binary_with_options(
                    output,
                    prob_bits,
                    options.backoff_bits.unwrap_or(prob_bits),
                    pointer_bits,
                    options.include_vocab,
                ),
            (Some(prob_bits), None) => model.write_kenlm_quant_trie_binary_with_options(
                output,
                prob_bits,
                options.backoff_bits.unwrap_or(prob_bits),
                options.include_vocab,
            ),
            (None, Some(pointer_bits)) => model.write_kenlm_array_trie_binary_with_options(
                output,
                pointer_bits,
                options.include_vocab,
            ),
            (None, None) => {
                model.write_kenlm_trie_binary_with_options(output, options.include_vocab)
            }
        },
    };
    if let Err(err) = write_result {
        eprintln!("{program}: failed to write {output}: {err}");
        return 1;
    }
    log::info!("finished build_binary: output={output}");
    0
}

fn inspect_build_binary_input(program: &str, path: &str) -> i32 {
    log::info!("inspecting model input: path={path}");
    match is_rust_binary(path) {
        Ok(true) => match Model::load(path) {
            Ok(model) => {
                println!(
                    "rust binary cache: order={} ngrams={}",
                    model.order(),
                    model.ngrams().len()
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
                    model.ngrams().len()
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

fn build_binary_usage(program: &str) {
    eprintln!(
        "usage: {program} [-u LOG10_UNK] [-s] [-i] [-v] [-w mmap|after] [-p MULT] [-T TEMP] [-S MEM] [-m MB] [-q BITS] [-b BITS] [-a BITS] [type] INPUT OUTPUT"
    );
    eprintln!("       {program} INPUT OUTPUT   # write KenLM PROBING mmap binary");
    eprintln!("       {program} rust INPUT OUTPUT   # write Rust binary cache");
    eprintln!(
        "       {program} [-r \"LOWER1 LOWER2 ...\"] probing INPUT OUTPUT   # write KenLM PROBING mmap binary, or REST_PROBING with -r"
    );
    eprintln!(
        "       {program} [-r \"LOWER1 LOWER2 ...\"] rest_probing INPUT OUTPUT   # write KenLM REST_PROBING mmap binary"
    );
    eprintln!("       {program} trie INPUT OUTPUT   # write plain KenLM TRIE mmap binary");
    eprintln!(
        "       {program} -q BITS trie INPUT OUTPUT   # write quantized KenLM TRIE mmap binary"
    );
    eprintln!(
        "       {program} -a BITS trie INPUT OUTPUT   # write array-compressed KenLM TRIE mmap binary"
    );
    eprintln!(
        "       {program} -q BITS -a BITS trie INPUT OUTPUT   # write quantized array-compressed KenLM TRIE mmap binary"
    );
    eprintln!("       {program} MODEL          # inspect Rust cache, KenLM metadata, or ARPA size");
}
