use std::io::{self, Write};

use clap::{Arg, ArgAction, Command};
use kenlm_core::{Config, LoadMethod, Model};

use crate::commands::shared::{
    add_text_input_args, process_text_input_lines, string_arg, validate_text_input_args,
};

pub fn query_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("query", String::as_str);
    let matches = match add_text_input_args(
        Command::new("query")
            .disable_help_flag(true)
            .arg(
                Arg::new("no-sentence-context")
                    .short('n')
                    .action(ArgAction::SetTrue),
            )
            .arg(Arg::new("flush").short('b').action(ArgAction::SetTrue))
            .arg(Arg::new("verbosity").short('v').num_args(1))
            .arg(Arg::new("load-mode").short('l').num_args(1)),
    )
    .arg(
        Arg::new("help")
            .short('h')
            .long("help")
            .action(ArgAction::SetTrue),
    )
    .arg(
        Arg::new("model")
            .num_args(1)
            .required_unless_present("help"),
    )
    .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) if err.kind() == clap::error::ErrorKind::DisplayHelp => {
            query_usage(program);
            return 0;
        }
        Err(err) => {
            eprintln!("{err}");
            query_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        query_usage(program);
        return 0;
    }

    let sentence_context = !matches.get_flag("no-sentence-context");
    let flush = matches.get_flag("flush");
    let mut print_word = false;
    let mut print_sentence = false;
    let mut print_summary = false;
    if let Some(verbosity) = matches.get_one::<String>("verbosity") {
        match verbosity.as_str() {
            "word" | "2" => {
                print_word = true;
                if verbosity == "2" {
                    print_sentence = true;
                    print_summary = true;
                }
            }
            "sentence" | "1" => {
                print_sentence = true;
                if verbosity == "1" {
                    print_summary = true;
                }
            }
            "summary" | "0" => print_summary = true,
            _ => {
                query_usage(program);
                return 2;
            }
        }
    } else {
        print_word = true;
        print_sentence = true;
        print_summary = true;
    }

    let load_method = match string_arg(&matches, "load-mode").as_deref() {
        None => Config::default().load_method,
        Some("lazy") => LoadMethod::Lazy,
        Some("populate") => LoadMethod::PopulateOrRead,
        Some("read") => LoadMethod::Read,
        Some("parallel") => LoadMethod::ParallelRead,
        Some(_) => {
            query_usage(program);
            return 2;
        }
    };

    let model_path = matches
        .get_one::<String>("model")
        .expect("required by clap")
        .clone();
    let text_path = string_arg(&matches, "text");
    let text_dir = string_arg(&matches, "text-dir");
    let text_field = string_arg(&matches, "text-field");
    if !validate_text_input_args(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
    ) {
        return 2;
    }

    log::info!(
        "starting query: model={} load_method={load_method:?} sentence_context={} flush={} print_word={} print_sentence={} print_summary={} text_path={} text_dir={}",
        model_path,
        sentence_context,
        flush,
        print_word,
        print_sentence,
        print_summary,
        text_path.as_deref().unwrap_or("<stdin>"),
        text_dir.as_deref().unwrap_or("")
    );
    let config = Config {
        load_method,
        ..Config::default()
    };
    let model = match Model::load_with_config(&model_path, &config) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("query: {err}");
            return 1;
        }
    };

    let stdout = io::stdout();
    let mut out = stdout.lock();
    // Rounding errors would add up in f32.
    let mut total_score = 0.0_f64;
    let mut total_oov = 0_u64;
    let mut total_tokens = 0_u64;
    let mut sentence_count = 0_u64;
    let processed = process_text_input_lines(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
        |sentence| {
            sentence_count += 1;
            let scores = model.full_scores(&sentence, sentence_context, sentence_context);
            let mut sentence_score = 0.0_f32;
            let mut words = kenlm_core::split_tokens(&sentence);
            for score in &scores {
                let word = words.next().unwrap_or("</s>");
                sentence_score += score.log_prob;
                total_tokens += 1;
                if score.oov {
                    total_oov += 1;
                }
                if print_word {
                    let vocab_id = if score.oov {
                        0
                    } else {
                        model.vocabulary().index(word).unwrap_or(0)
                    };
                    if writeln!(
                        out,
                        "{word}={vocab_id} {} {:.10}",
                        score.ngram_length, score.log_prob
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }
            total_score += f64::from(sentence_score);
            if print_sentence
                && writeln!(
                    out,
                    "Total: {:.10} OOV: {}",
                    sentence_score,
                    scores.iter().filter(|score| score.oov).count()
                )
                .is_err()
            {
                return false;
            }
            !flush || out.flush().is_ok()
        },
    );
    if !processed {
        return 1;
    }
    if print_summary {
        let ppl_tokens = total_tokens.max(1) as f64;
        let perplexity = 10.0_f64.powf(-total_score / ppl_tokens);
        if writeln!(
            out,
            "Summary: sentences={sentence_count} tokens={total_tokens} total_log10={total_score:.10} oov={total_oov} perplexity={perplexity:.10}"
        )
        .is_err()
        {
            return 1;
        }
    }
    log::info!("finished query: sentences={sentence_count} tokens={total_tokens} oov={total_oov}");
    0
}

pub fn fragment_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("fragment", String::as_str);
    let matches = match add_text_input_args(Command::new("fragment").disable_help_flag(true))
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("model")
                .num_args(1)
                .required_unless_present("help"),
        )
        .try_get_matches_from(args.clone())
    {
        Ok(matches) => matches,
        Err(err) => {
            eprintln!("{err}");
            fragment_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        fragment_usage(program);
        return 0;
    }
    let model_path = matches
        .get_one::<String>("model")
        .expect("required by clap");
    let text_path = string_arg(&matches, "text");
    let text_dir = string_arg(&matches, "text-dir");
    let text_field = string_arg(&matches, "text-field");
    if !validate_text_input_args(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
    ) {
        return 2;
    }
    log::info!(
        "starting fragment scoring: model={} text_path={} text_dir={}",
        model_path,
        text_path.as_deref().unwrap_or("<stdin>"),
        text_dir.as_deref().unwrap_or("")
    );
    let model = match Model::load(model_path) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("fragment: {err}");
            return 1;
        }
    };

    let mut fragment_count = 0usize;
    let processed = process_text_input_lines(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
        |fragment| {
            fragment_count += 1;
            println!("{:.10}", model.score_sentence(&fragment, false, false));
            true
        },
    );
    if !processed {
        return 1;
    }
    log::info!("finished fragment scoring: fragments={fragment_count}");
    0
}

fn fragment_usage(program: &str) {
    eprintln!(
        "usage: {program} [--text CORPUS | --text_dir DIR --text_field FIELD] MODEL < fragments"
    );
    eprintln!(
        "Scores fragments without sentence context. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD."
    );
}

pub(crate) fn query_usage(program: &str) {
    eprintln!(
        "usage: {program} [-b] [-n] [-v summary|sentence|word] [-l lazy|populate|read|parallel] [--text CORPUS | --text_dir DIR --text_field FIELD] MODEL < sentences"
    );
    eprintln!(
        "-l chooses how to load binary models: map them lazily, map and populate them (default), or read them into memory."
    );
    eprintln!(
        "Rust query prints sentence scores. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD."
    );
}
