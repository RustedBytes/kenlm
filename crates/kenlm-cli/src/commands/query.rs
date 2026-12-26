use std::io::{self, Write};

use clap::{Parser, ValueEnum};
use kenlm_core::{Config, LoadMethod, Model};
use rayon::prelude::*;

use crate::commands::shared::{
    TextInput, configure_threads, parse_args, positive_integer, process_text_input_batches,
    process_text_input_lines, without_line_end,
};

/// Score sentences with a language model
#[derive(Debug, Parser)]
#[command(name = "query", version)]
struct QueryArgs {
    /// Score without <s> and </s> around every line
    #[arg(short = 'n')]
    no_sentence_context: bool,
    /// Accepted for compatibility: results are always written at once
    #[arg(short = 'b')]
    flush: bool,
    /// What to print
    #[arg(short, value_enum, value_name = "LEVEL", default_value_t = Verbosity::All)]
    verbosity: Verbosity,
    /// How to load binary models
    #[arg(short, value_enum, value_name = "METHOD", default_value_t = LoadMode::Populate)]
    load_mode: LoadMode,
    /// Number of threads, which does not change the output [default: all processors]
    #[arg(long, value_name = "N", value_parser = positive_integer)]
    threads: Option<usize>,
    #[command(flatten)]
    input: TextInput,
    /// ARPA or binary file
    model: String,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Verbosity {
    /// Totals of the whole input
    #[value(alias = "0")]
    Summary,
    /// Totals of every sentence
    Sentence,
    /// Scores of every word
    Word,
    /// Sentences and summary
    #[value(name = "1")]
    SentenceAndSummary,
    /// Everything
    #[value(name = "2")]
    All,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum LoadMode {
    /// Map the file and read its parts when they are needed
    Lazy,
    /// Map the file and read all of it
    Populate,
    /// Read the file into memory
    Read,
    /// Read the file into memory with several threads
    Parallel,
}

pub fn query_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<QueryArgs>(args, "query") {
        Ok((program, options)) => query(&program, &options),
        Err(status) => status,
    }
}

fn query(program: &str, options: &QueryArgs) -> i32 {
    let sentence_context = !options.no_sentence_context;
    let print_word = matches!(options.verbosity, Verbosity::Word | Verbosity::All);
    let print_sentence = matches!(
        options.verbosity,
        Verbosity::Sentence | Verbosity::SentenceAndSummary | Verbosity::All
    );
    let print_summary = matches!(
        options.verbosity,
        Verbosity::Summary | Verbosity::SentenceAndSummary | Verbosity::All
    );
    let load_method = match options.load_mode {
        LoadMode::Lazy => LoadMethod::Lazy,
        LoadMode::Populate => LoadMethod::PopulateOrRead,
        LoadMode::Read => LoadMethod::Read,
        LoadMode::Parallel => LoadMethod::ParallelRead,
    };

    log::info!(
        "starting query: model={} load_method={load_method:?} sentence_context={} flush={} print_word={} print_sentence={} print_summary={} text_path={} text_dir={}",
        options.model,
        sentence_context,
        options.flush,
        print_word,
        print_sentence,
        print_summary,
        options.input.path(),
        options.input.directory()
    );
    let config = Config {
        load_method,
        ..Config::default()
    };
    let model = match Model::load_with_config(&options.model, &config) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("query: {err}");
            return 1;
        }
    };

    if let Err(status) = configure_threads(program, options.threads) {
        return status;
    }
    let scoring = ScoreOptions {
        model: &model,
        sentence_context,
        print_word,
        print_sentence,
    };
    let parallel = options.threads != Some(1);
    let stdout = io::stdout();
    let mut out = stdout.lock();
    // Rounding errors would add up in f32.
    let mut total_score = 0.0_f64;
    let mut total_oov = 0_u64;
    let mut total_tokens = 0_u64;
    let mut sentence_count = 0_u64;
    let processed = process_text_input_batches(program, &options.input, |batch| {
        let sentences = batch
            .split_inclusive('\n')
            .map(without_line_end)
            .collect::<Vec<_>>();
        // Threads do not pay off for a few sentences.
        let results = if parallel && sentences.len() > SENTENCES_PER_TASK {
            sentences
                .par_chunks(SENTENCES_PER_TASK)
                .map(|sentences| scoring.score(sentences))
                .collect::<Vec<_>>()
        } else {
            vec![scoring.score(&sentences)]
        };
        sentence_count += sentences.len() as u64;
        for result in results {
            // One by one, so that the sum does not depend on the batches.
            for score in result.totals {
                total_score += f64::from(score);
            }
            total_oov += result.oov;
            total_tokens += result.tokens;
            if out.write_all(&result.output).is_err() {
                return false;
            }
        }
        // Nobody should wait for results until there is more input.
        out.flush().is_ok()
    });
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

/// Few enough to share the work evenly, many enough to be worth a task.
const SENTENCES_PER_TASK: usize = 128;

struct ScoreOptions<'a> {
    model: &'a Model,
    sentence_context: bool,
    print_word: bool,
    print_sentence: bool,
}

/// The results for some consecutive sentences.
#[derive(Default)]
struct Scored {
    output: Vec<u8>,
    /// Log10 probability of every sentence.
    totals: Vec<f32>,
    tokens: u64,
    oov: u64,
}

impl ScoreOptions<'_> {
    fn score(&self, sentences: &[&str]) -> Scored {
        let mut scorer = self.model.scorer();
        let mut result = Scored::default();
        for sentence in sentences {
            let scores = scorer.full_scores(sentence, self.sentence_context, self.sentence_context);
            if self.print_word {
                let words = kenlm_core::split_tokens(sentence).chain(["</s>"]);
                for (score, word) in scores.iter().zip(words) {
                    let vocab_id = if score.oov {
                        0
                    } else {
                        self.model.vocabulary().index(word).unwrap_or(0)
                    };
                    // Writing to memory does not fail.
                    let _ = writeln!(
                        result.output,
                        "{word}={vocab_id} {} {:.10}",
                        score.ngram_length, score.log_prob
                    );
                }
            }
            let total = scores
                .iter()
                .fold(0.0_f32, |total, score| total + score.log_prob);
            let oov = scores.iter().filter(|score| score.oov).count();
            if self.print_sentence {
                let _ = writeln!(result.output, "Total: {total:.10} OOV: {oov}");
            }
            result.totals.push(total);
            result.tokens += scores.len() as u64;
            result.oov += oov as u64;
        }
        result
    }
}

/// Score text without sentence context, line by line
#[derive(Debug, Parser)]
#[command(name = "fragment", version)]
struct FragmentArgs {
    #[command(flatten)]
    input: TextInput,
    /// ARPA or binary file
    model: String,
}

pub fn fragment_main(args: impl IntoIterator<Item = String>) -> i32 {
    match parse_args::<FragmentArgs>(args, "fragment") {
        Ok((program, options)) => fragment(&program, &options),
        Err(status) => status,
    }
}

fn fragment(program: &str, options: &FragmentArgs) -> i32 {
    log::info!(
        "starting fragment scoring: model={} text_path={} text_dir={}",
        options.model,
        options.input.path(),
        options.input.directory()
    );
    let model = match Model::load(&options.model) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("fragment: {err}");
            return 1;
        }
    };

    let mut fragment_count = 0usize;
    let processed = process_text_input_lines(program, &options.input, |fragment| {
        fragment_count += 1;
        println!("{:.10}", model.score_sentence(&fragment, false, false));
        true
    });
    if !processed {
        return 1;
    }
    log::info!("finished fragment scoring: fragments={fragment_count}");
    0
}
