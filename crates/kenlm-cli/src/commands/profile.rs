use std::time::Instant;

use clap::Parser;
use kenlm_core::Model;

use crate::commands::shared::{TextInput, collect_text_input_lines, parse_args, positive_integer};

/// Score text repeatedly and report the time for loading, reading and scoring
#[derive(Debug, Parser)]
#[command(name = "kenlm_profile", version)]
struct ProfileArgs {
    /// How often to score the text
    #[arg(short, long, value_name = "N", default_value = "1", value_parser = positive_integer)]
    repeat: usize,
    #[command(flatten)]
    input: TextInput,
    /// ARPA or binary file
    model: String,
}

pub fn profile_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<ProfileArgs>(args, "kenlm_profile") {
        Ok((program, options)) => profile(&program, &options),
        Err(status) => status,
    }
}

fn profile(program: &str, options: &ProfileArgs) -> i32 {
    let repeat = options.repeat;
    log::info!(
        "starting profile: model={} repeat={} text_path={} text_dir={}",
        options.model,
        repeat,
        options.input.path(),
        options.input.directory()
    );

    let load_start = Instant::now();
    let model = match Model::load(&options.model) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("{program}: {err}");
            return 1;
        }
    };
    let load_elapsed = load_start.elapsed();

    let read_start = Instant::now();
    let Some(sentences) = collect_text_input_lines(program, &options.input) else {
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
