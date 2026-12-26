use std::fs;
use std::io::{self, BufReader, Read};

use clap::{Arg, ArgAction, Command};
use kenlm_core::Model;
use kenlm_filter::{FilterConfig, FilterMode, parse_vocab};

use crate::commands::shared::string_values;

pub fn filter_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("filter", String::as_str);
    let matches = match Command::new("filter")
        .disable_help_flag(true)
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(Arg::new("token").num_args(0..).allow_hyphen_values(true))
        .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            filter_usage(program);
            return 2;
        }
    };
    let tokens = string_values(&matches, "token");
    if matches.get_flag("help") || tokens.len() < 3 {
        filter_usage(program);
        return if matches.get_flag("help") { 0 } else { 2 };
    }

    let mut mode = FilterMode::Single;
    let mut context_only = false;
    let mut raw_format = false;
    let mut phrase_mode = false;
    let mut vocab_path = None::<String>;
    let mut model_path = None::<String>;
    let mut positional = Vec::new();
    for arg in tokens {
        if arg == "copy" {
            mode = FilterMode::Copy;
        } else if arg == "single" {
            mode = FilterMode::Single;
        } else if arg == "multiple" {
            mode = FilterMode::Multiple;
        } else if arg == "union" {
            mode = FilterMode::Union;
        } else if arg == "context" {
            context_only = true;
        } else if arg == "arpa" {
        } else if arg == "raw" {
            raw_format = true;
        } else if arg == "phrase" {
            phrase_mode = true;
        } else if arg.starts_with("threads:") {
            if !valid_positive_compat_value(&arg, "threads:") {
                eprintln!("{program}: threads must be a positive integer");
                return 2;
            }
        } else if arg.starts_with("batch_size:") {
            if !valid_positive_compat_value(&arg, "batch_size:") {
                eprintln!("{program}: batch_size must be a positive integer");
                return 2;
            }
        } else if let Some(path) = arg.strip_prefix("vocab:") {
            if vocab_path.replace(path.to_owned()).is_some() {
                eprintln!("{program}: duplicate vocab input");
                return 2;
            }
        } else if let Some(path) = arg.strip_prefix("model:") {
            if model_path.replace(path.to_owned()).is_some() {
                eprintln!("{program}: duplicate model input");
                return 2;
            }
        } else {
            positional.push(arg);
        }
    }

    if positional.len() != 1 || model_path.is_none() {
        filter_usage(program);
        return 2;
    }
    if phrase_mode && !matches!(mode, FilterMode::Multiple | FilterMode::Union) {
        eprintln!("{program}: phrase constraints currently only work in multiple or union mode");
        return 2;
    }

    let model_path = model_path.expect("checked above");
    let out_path = &positional[0];
    log::info!(
        "starting filter: model={model_path} output={out_path} mode={mode:?} raw={raw_format} phrase={phrase_mode} context_only={context_only}"
    );

    let vocab_text = match vocab_path {
        Some(vocab_path) => match fs::read_to_string(&vocab_path) {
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
                let input = match fs::File::open(&model_path) {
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
                let input = match fs::File::open(&model_path) {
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
                let input = match fs::File::open(&model_path) {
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
            let input = match fs::File::open(&model_path) {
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

    let model = match Model::load(&model_path) {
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
            let outputs = kenlm_filter::filter_arpa_phrase_multiple(&model, &phrases, context_only);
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

fn valid_positive_compat_value(value: &str, prefix: &str) -> bool {
    value
        .strip_prefix(prefix)
        .and_then(|raw| raw.parse::<usize>().ok())
        .is_some_and(|parsed| parsed > 0)
}

pub fn phrase_table_vocab_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("phrase_table_vocab", String::as_str);
    let matches = match Command::new("phrase_table_vocab")
        .disable_help_flag(true)
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("source")
                .num_args(1)
                .required_unless_present("help"),
        )
        .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            eprintln!("usage: {program} SOURCE_TEXT < phrase-table");
            return 2;
        }
    };
    if matches.get_flag("help") {
        eprintln!("usage: {program} SOURCE_TEXT < phrase-table");
        return 0;
    }
    let source_path = matches
        .get_one::<String>("source")
        .expect("required by clap");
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

pub(crate) fn filter_usage(program: &str) {
    eprintln!(
        "usage: {program} [copy|single|multiple|union] [context] [arpa|raw] [vocab:VOCAB] model:MODEL OUT"
    );
    eprintln!(
        "Rust filter supports ARPA and raw vocab filtering for single/multiple/union-style outputs. If vocab:VOCAB is omitted, vocab is read from stdin."
    );
}
