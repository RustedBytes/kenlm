use std::time::Instant;

use clap::Parser;
use kenlm_core::Model;

use crate::commands::shared::{TextInput, parse_args, process_text_input_lines};

/// Score text and report the throughput
#[derive(Debug, Parser)]
#[command(name = "kenlm_benchmark", version)]
struct BenchmarkArgs {
    #[command(flatten)]
    input: TextInput,
    /// ARPA or binary file
    model: String,
}

pub fn benchmark_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<BenchmarkArgs>(args, "kenlm_benchmark") {
        Ok((program, options)) => benchmark(&program, &options),
        Err(status) => status,
    }
}

fn benchmark(program: &str, options: &BenchmarkArgs) -> i32 {
    log::info!(
        "starting benchmark: model={} text_path={} text_dir={}",
        options.model,
        options.input.path(),
        options.input.directory()
    );
    let model = match Model::load(&options.model) {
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
    let processed = process_text_input_lines(program, &options.input, |sentence| {
        sentence_count += 1;
        token_count += kenlm_core::split_tokens(&sentence).count() as u64;
        total += model.score_sentence(&sentence, true, true);
        true
    });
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
