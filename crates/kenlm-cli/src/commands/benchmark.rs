use std::time::Instant;

use clap::{Arg, ArgAction, Command};
use kenlm_core::Model;

use crate::commands::shared::{
    add_text_input_args, process_text_input_lines, string_arg, validate_text_input_args,
};

pub fn benchmark_main(args: impl IntoIterator<Item = String>) -> i32 {
    let args = args.into_iter().collect::<Vec<_>>();
    let program = args.first().map_or("kenlm_benchmark", String::as_str);
    let matches = match add_text_input_args(Command::new("kenlm_benchmark").disable_help_flag(true))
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
            benchmark_usage(program);
            return 2;
        }
    };
    if matches.get_flag("help") {
        benchmark_usage(program);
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
        "starting benchmark: model={} text_path={} text_dir={}",
        model_path,
        text_path.as_deref().unwrap_or("<stdin>"),
        text_dir.as_deref().unwrap_or("")
    );
    let model = match Model::load(model_path) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: {err}");
            return 1;
        }
    };
    let mut sentence_count = 0_u64;
    let mut token_count = 0_u64;
    let mut total = 0.0_f32;
    let start = Instant::now();
    let processed = process_text_input_lines(
        program,
        text_path.as_deref(),
        text_dir.as_deref(),
        text_field.as_deref(),
        |sentence| {
            sentence_count += 1;
            token_count += kenlm_core::split_tokens(&sentence).count() as u64;
            total += model.score_sentence(&sentence, true, true);
            true
        },
    );
    if !processed {
        return 1;
    }
    let elapsed = start.elapsed();
    let seconds = elapsed.as_secs_f64().max(f64::MIN_POSITIVE);
    println!("sentences={sentence_count}");
    println!("tokens={token_count}");
    println!("total_log10={total:.10}");
    println!("seconds={seconds:.6}");
    println!("tokens_per_second={:.2}", token_count as f64 / seconds);
    log::info!(
        "finished benchmark: sentences={sentence_count} tokens={token_count} seconds={seconds:.6}"
    );
    0
}

fn benchmark_usage(program: &str) {
    eprintln!(
        "usage: {program} [--text CORPUS | --text_dir DIR --text_field FIELD] MODEL < sentences"
    );
    eprintln!(
        "Scores input sentences and reports throughput. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD."
    );
}
