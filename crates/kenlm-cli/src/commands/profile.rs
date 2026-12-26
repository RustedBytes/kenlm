use std::time::Instant;

use clap::{Arg, ArgAction, Command};
use kenlm_core::Model;

use crate::commands::shared::{
    add_text_input_args, collect_text_input_lines, string_arg, validate_text_input_args,
};

pub fn profile_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("kenlm_profile", String::as_str);
    let matches = match add_text_input_args(
        Command::new("kenlm_profile").disable_help_flag(true).arg(
            Arg::new("repeat")
                .short('r')
                .long("repeat")
                .num_args(1)
                .default_value("1"),
        ),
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
        Err(err) => {
            eprintln!("{err}");
            profile_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        profile_usage(program);
        return 0;
    }

    let repeat = match matches
        .get_one::<String>("repeat")
        .expect("defaulted by clap")
        .parse::<usize>()
    {
        Ok(value) if value > 0 => value,
        _ => {
            eprintln!("{program}: repeat must be a positive integer");
            return 2;
        }
    };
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
        "starting profile: model={} repeat={} text_path={} text_dir={}",
        model_path,
        repeat,
        text_path.as_deref().unwrap_or("<stdin>"),
        text_dir.as_deref().unwrap_or("")
    );

    let load_start = Instant::now();
    let model = match Model::load(model_path) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: {err}");
            return 1;
        }
    };
    let load_elapsed = load_start.elapsed();

    let read_start = Instant::now();
    let Some(sentences) = collect_text_input_lines(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
    ) else {
        return 1;
    };
    let read_elapsed = read_start.elapsed();
    let tokens_per_repeat = sentences
        .iter()
        .map(|sentence| kenlm_core::split_tokens(sentence).count() as u64)
        .sum::<u64>();

    let score_start = Instant::now();
    let mut total = 0.0_f32;
    for _ in 0..repeat {
        for sentence in &sentences {
            total += std::hint::black_box(model.score_sentence(sentence, true, true));
        }
    }
    let score_elapsed = score_start.elapsed();

    let score_seconds = score_elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
    let total_tokens = tokens_per_repeat * repeat as u64;
    println!("sentences_per_repeat={}", sentences.len());
    println!("repeat={repeat}");
    println!("tokens={total_tokens}");
    println!("total_log10={total:.10}");
    println!("load_seconds={:.6}", load_elapsed.as_secs_f64());
    println!("read_seconds={:.6}", read_elapsed.as_secs_f64());
    println!("score_seconds={score_seconds:.6}");
    println!(
        "score_tokens_per_second={:.2}",
        total_tokens as f64 / score_seconds
    );
    log::info!(
        "finished profile: sentences={} repeat={} tokens={} load_seconds={:.6} read_seconds={:.6} score_seconds={:.6}",
        sentences.len(),
        repeat,
        total_tokens,
        load_elapsed.as_secs_f64(),
        read_elapsed.as_secs_f64(),
        score_seconds
    );
    0
}

fn profile_usage(program: &str) {
    eprintln!(
        "usage: {program} [-r REPEAT] [--text CORPUS | --text_dir DIR --text_field FIELD] MODEL < sentences"
    );
    eprintln!(
        "Runs a repeatable scoring workload and reports load/read/score timings. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD."
    );
}
