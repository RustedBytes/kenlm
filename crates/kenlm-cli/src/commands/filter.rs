use std::fs;
use std::io::{self, BufReader, Read};
use std::str::FromStr;

use clap::Parser;
use kenlm_core::Model;
use kenlm_filter::{FilterConfig, FilterMode, parse_vocab};

use crate::commands::shared::{parse_args, positive_integer, usage_error};

/// Keep only the n-grams of a model that a vocabulary can use
#[derive(Debug, Parser)]
#[command(
    name = "filter",
    version,
    override_usage = "filter [copy|single|multiple|union] [context] [phrase] [arpa|raw] [threads:N] [batch_size:N] [vocab:VOCAB] model:MODEL OUTPUT"
)]
struct FilterArgs {
    /// Settings in any order, and the output file
    ///
    /// single:       keep what the words of the whole vocabulary allow (default)
    /// multiple:     write one output for every line of the vocabulary
    /// union:        keep what any line of the vocabulary allows
    /// copy:         keep everything
    /// context:      check only the context of n-grams, not their last word
    /// phrase:       the vocabulary has phrases; for multiple and union
    /// arpa, raw:    format of the model (default: arpa)
    /// vocab:VOCAB   file with the vocabulary (default: stdin)
    /// model:MODEL   file with the model
    /// threads:N, batch_size:N   accepted for compatibility
    #[arg(value_name = "SETTING", required = true, num_args = 3.., verbatim_doc_comment)]
    settings: Vec<FilterSetting>,
}

#[derive(Clone, Debug)]
enum FilterSetting {
    Mode(FilterMode),
    Context,
    Phrase,
    Arpa,
    Raw,
    /// Sizes that only the C++ program needs.
    Ignored,
    Vocabulary(String),
    Model(String),
    Output(String),
}

impl FromStr for FilterSetting {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Ok(match raw {
            "copy" => Self::Mode(FilterMode::Copy),
            "single" => Self::Mode(FilterMode::Single),
            "multiple" => Self::Mode(FilterMode::Multiple),
            "union" => Self::Mode(FilterMode::Union),
            "context" => Self::Context,
            "phrase" => Self::Phrase,
            "arpa" => Self::Arpa,
            "raw" => Self::Raw,
            _ => match raw.split_once(':') {
                Some((name @ ("threads" | "batch_size"), value)) => {
                    positive_integer(value).map_err(|message| format!("{name} {message}"))?;
                    Self::Ignored
                }
                Some(("vocab", path)) => Self::Vocabulary(path.to_owned()),
                Some(("model", path)) => Self::Model(path.to_owned()),
                _ => Self::Output(raw.to_owned()),
            },
        })
    }
}

pub fn filter_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<FilterArgs>(args, "filter") {
        Ok((program, options)) => filter(&program, &options),
        Err(status) => status,
    }
}

fn filter(program: &str, options: &FilterArgs) -> i32 {
    let mut mode = FilterMode::Single;
    let mut context_only = false;
    let mut raw_format = false;
    let mut phrase_mode = false;
    let mut vocab_path = None;
    let mut model_path = None;
    let mut out_path = None;
    for setting in &options.settings {
        let (path, target, name) = match setting {
            FilterSetting::Mode(new) => {
                mode = *new;
                continue;
            }
            FilterSetting::Context => {
                context_only = true;
                continue;
            }
            FilterSetting::Phrase => {
                phrase_mode = true;
                continue;
            }
            FilterSetting::Raw => {
                raw_format = true;
                continue;
            }
            FilterSetting::Arpa | FilterSetting::Ignored => continue,
            FilterSetting::Vocabulary(path) => (path, &mut vocab_path, "vocab input"),
            FilterSetting::Model(path) => (path, &mut model_path, "model input"),
            FilterSetting::Output(path) => (path, &mut out_path, "output"),
        };
        if let Some(first) = target.replace(path) {
            return usage_error::<FilterArgs>(format!("duplicate {name}: {first} and {path}"));
        }
    }
    let Some(model_path) = model_path else {
        return usage_error::<FilterArgs>("model:MODEL is required");
    };
    let Some(out_path) = out_path else {
        return usage_error::<FilterArgs>("the output file is required");
    };
    if phrase_mode && !matches!(mode, FilterMode::Multiple | FilterMode::Union) {
        return usage_error::<FilterArgs>(
            "phrase constraints currently only work in multiple or union mode",
        );
    }
    log::info!(
        "starting filter: model={model_path} output={out_path} mode={mode:?} raw={raw_format} phrase={phrase_mode} context_only={context_only}"
    );

    let vocab_text = match vocab_path {
        Some(vocab_path) => match fs::read_to_string(vocab_path) {
            Ok(text) => text,
            Err(err) => {
                eprintln!("{program}: failed to read vocab {vocab_path}: {err}");
                return 1;
            }
        },
        None if mode == FilterMode::Copy => String::new(),
        None => {
            let mut text = String::new();
            if let Err(err) = io::stdin().read_to_string(&mut text) {
                eprintln!("{program}: failed to read vocab from stdin: {err}");
                return 1;
            }
            text
        }
    };
    if raw_format {
        if phrase_mode {
            let phrases = kenlm_filter::parse_phrase_vocab(&vocab_text);
            if mode == FilterMode::Multiple {
                let mut outputs = Vec::with_capacity(phrases.sentence_count());
                for idx in 0..phrases.sentence_count() {
                    let path = format!("{out_path}{idx}");
                    match fs::File::create(&path) {
                        Ok(file) => outputs.push(file),
                        Err(err) => {
                            eprintln!("{program}: failed to create output {path}: {err}");
                            return 1;
                        }
                    }
                }
                let input = match fs::File::open(model_path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to read model {model_path}: {err}");
                        return 1;
                    }
                };
                if let Err(err) = kenlm_filter::filter_raw_phrase_multiple(
                    BufReader::new(input),
                    &phrases,
                    context_only,
                    &mut outputs,
                ) {
                    eprintln!("{program}: failed to filter raw phrase input: {err}");
                    return 1;
                }
            } else {
                let input = match fs::File::open(model_path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to read model {model_path}: {err}");
                        return 1;
                    }
                };
                let mut out = match fs::File::create(out_path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to create output {out_path}: {err}");
                        return 1;
                    }
                };
                if let Err(err) = kenlm_filter::filter_raw_phrase_union(
                    BufReader::new(input),
                    &phrases,
                    context_only,
                    &mut out,
                ) {
                    eprintln!("{program}: failed to filter raw phrase input: {err}");
                    return 1;
                }
            }
            log::info!("finished raw phrase filter");
            return 0;
        }
        if mode == FilterMode::Multiple {
            for (idx, line) in vocab_text.lines().enumerate() {
                let input = match fs::File::open(model_path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to read model {model_path}: {err}");
                        return 1;
                    }
                };
                let path = format!("{out_path}{idx}");
                let mut out = match fs::File::create(&path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to create output {path}: {err}");
                        return 1;
                    }
                };
                if let Err(err) = kenlm_filter::filter_raw(
                    BufReader::new(input),
                    &parse_vocab(line),
                    context_only,
                    &mut out,
                ) {
                    eprintln!("{program}: failed to filter raw input for vocab line {idx}: {err}");
                    return 1;
                }
            }
        } else {
            let input = match fs::File::open(model_path) {
                Ok(file) => file,
                Err(err) => {
                    eprintln!("{program}: failed to read model {model_path}: {err}");
                    return 1;
                }
            };
            let mut out = match fs::File::create(out_path) {
                Ok(file) => file,
                Err(err) => {
                    eprintln!("{program}: failed to create output {out_path}: {err}");
                    return 1;
                }
            };
            if let Err(err) = kenlm_filter::filter_raw(
                BufReader::new(input),
                &parse_vocab(&vocab_text),
                context_only,
                &mut out,
            ) {
                eprintln!("{program}: failed to filter raw input: {err}");
                return 1;
            }
        }
        log::info!("finished raw filter");
        return 0;
    }

    let model = match Model::load(model_path) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: failed to read model {model_path}: {err}");
            return 1;
        }
    };
    let config = FilterConfig { mode, context_only };
    if phrase_mode {
        let phrases = kenlm_filter::parse_phrase_vocab(&vocab_text);
        if mode == FilterMode::Multiple {
            let outputs =
                match kenlm_filter::filter_arpa_phrase_multiple(&model, &phrases, context_only) {
                    Ok(outputs) => outputs,
                    Err(err) => {
                        eprintln!("{program}: failed to filter model {model_path}: {err}");
                        return 1;
                    }
                };
            for (idx, entries) in outputs.iter().enumerate() {
                let path = format!("{out_path}{idx}");
                let mut out = match fs::File::create(&path) {
                    Ok(file) => file,
                    Err(err) => {
                        eprintln!("{program}: failed to create output {path}: {err}");
                        return 1;
                    }
                };
                if let Err(err) =
                    kenlm_core::write_arpa_entries(model.order(), entries.iter(), &mut out)
                {
                    eprintln!(
                        "{program}: failed to filter ARPA phrase input for vocab line {idx}: {err}"
                    );
                    return 1;
                }
            }
        } else {
            let mut out = match fs::File::create(out_path) {
                Ok(file) => file,
                Err(err) => {
                    eprintln!("{program}: failed to create output {out_path}: {err}");
                    return 1;
                }
            };
            if let Err(err) =
                kenlm_filter::filter_arpa_phrase_union(&model, &phrases, context_only, &mut out)
            {
                eprintln!("{program}: failed to filter ARPA phrase input: {err}");
                return 1;
            }
        }
        return 0;
    }
    if mode == FilterMode::Multiple {
        for (idx, line) in vocab_text.lines().enumerate() {
            let path = format!("{out_path}{idx}");
            let mut out = match fs::File::create(&path) {
                Ok(file) => file,
                Err(err) => {
                    eprintln!("{program}: failed to create output {path}: {err}");
                    return 1;
                }
            };
            let single_config = FilterConfig {
                mode: FilterMode::Single,
                context_only,
            };
            if let Err(err) =
                kenlm_filter::filter_arpa_for_vocab_text(&model, line, single_config, &mut out)
            {
                eprintln!("{program}: failed to filter ARPA for vocab line {idx}: {err}");
                return 1;
            }
        }
    } else {
        let mut out = match fs::File::create(out_path) {
            Ok(file) => file,
            Err(err) => {
                eprintln!("{program}: failed to create output {out_path}: {err}");
                return 1;
            }
        };
        if let Err(err) =
            kenlm_filter::filter_arpa(&model, &parse_vocab(&vocab_text), config, &mut out)
        {
            eprintln!("{program}: failed to filter ARPA: {err}");
            return 1;
        }
    }
    log::info!("finished filter");
    0
}

/// Print the target phrases that a phrase table has for every line of a text
///
/// The phrase table is read from stdin. `filter` reads the result as phrases.
#[derive(Debug, Parser)]
#[command(name = "phrase_table_vocab", version)]
struct PhraseTableVocabArgs {
    /// File with the source text
    #[arg(value_name = "SOURCE_TEXT")]
    source: String,
}

pub fn phrase_table_vocab_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<PhraseTableVocabArgs>(args, "phrase_table_vocab") {
        Ok((program, options)) => phrase_table_vocab(&program, &options),
        Err(status) => status,
    }
}

fn phrase_table_vocab(program: &str, options: &PhraseTableVocabArgs) -> i32 {
    let source_path = &options.source;
    log::info!("starting phrase_table_vocab: source={source_path}");
    let source = match fs::read_to_string(source_path) {
        Ok(source) => source,
        Err(err) => {
            eprintln!("{program}: failed to read source text {source_path}: {err}");
            return 1;
        }
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    if let Err(err) = kenlm_filter::phrase_table_vocab(&source, stdin.lock(), &mut out) {
        eprintln!("{program}: failed to process phrase table: {err}");
        return 1;
    }
    log::info!("finished phrase_table_vocab");
    0
}
