use std::path::PathBuf;

use clap::builder::BoolishValueParser;
use clap::{ArgAction, Parser};
use kenlm_build::{DiscountConfig, Smoothing};

use crate::commands::shared::{TextInput, parse_lmplz_size, positive_integer, usage_error};

/// Process exit status of a run that stopped early. Whoever creates it has
/// already reported the reason on stderr.
pub(super) type ExitStatus = i32;

pub(super) fn fail(
    program: &str,
    status: ExitStatus,
    message: impl std::fmt::Display,
) -> ExitStatus {
    eprintln!("{program}: {message}");
    status
}

/// Estimate a language model from text and write it as ARPA
///
/// Uses modified Kneser-Ney smoothing with estimated discounts, and sorts in
/// temporary files if the memory does not suffice.
#[derive(Debug, Parser)]
#[command(name = "lmplz", version)]
pub(super) struct LmplzArgs {
    /// Order of the model, which is the length of its longest n-grams
    #[arg(short, long, value_name = "N", value_parser = positive_integer)]
    pub(super) order: usize,
    #[command(flatten)]
    pub(super) input: TextInput,
    /// Write the model to this file instead of stdout
    #[arg(long, value_name = "FILE")]
    pub(super) arpa: Option<String>,
    /// Write intermediate files for interpolate, whose names start with this
    #[arg(long, value_name = "BASE")]
    pub(super) intermediate: Option<String>,
    /// Lua script with a function that changes or drops lines before counting
    #[arg(long = "text_filter", value_name = "SCRIPT")]
    pub(super) text_filter: Option<String>,
    /// Treat <s>, </s> and <unk> in the text as spaces instead of failing
    #[arg(long = "skip_symbols")]
    pub(super) skip_symbols: bool,

    /// Remove n-grams with at most this count, by order; the last one is for all higher orders
    #[arg(long, value_name = "COUNT", num_args = 1..)]
    pub(super) prune: Vec<u64>,
    /// Remove n-grams with words that are not in this file
    #[arg(long = "limit_vocab_file", value_name = "FILE")]
    pub(super) limit_vocab_file: Option<String>,
    /// Interpolate unigrams with the uniform distribution
    #[arg(
        long = "interpolate_unigrams",
        value_name = "BOOL",
        action = ArgAction::Set,
        num_args = 0..=1,
        default_value = "1",
        default_missing_value = "1",
        value_parser = BoolishValueParser::new()
    )]
    pub(super) interpolate_unigrams: bool,
    /// Assume at least this many words for the uniform distribution
    #[arg(long = "vocab_pad", value_name = "N", default_value_t = 0)]
    pub(super) vocab_pad: u64,

    /// Discounts for orders whose discounts cannot be estimated [default without values: 0.5 1 1.5]
    #[arg(
        long = "discount_fallback",
        value_name = "DISCOUNT",
        num_args = 0..=3,
        allow_negative_numbers = true
    )]
    discount_fallback: Option<Vec<f64>>,
    /// Fail if discounts cannot be estimated
    #[arg(long)]
    mkn_estimate_discounts: bool,
    /// Use fixed discounts
    #[arg(long, alias = "modified-kneser-ney")]
    mkn: bool,
    /// Use add-k smoothing, which keeps all counts in memory
    #[arg(
        long,
        value_name = "K",
        value_parser = finite_positive_number,
        allow_hyphen_values = true
    )]
    add_k: Option<f64>,

    /// Memory for sorting, such as 500M or 4G; the vocabulary comes on top [default: 1G]
    #[arg(
        short = 'S',
        long,
        alias = "sort_block",
        value_name = "SIZE",
        action = ArgAction::Append,
        value_parser = parse_lmplz_size
    )]
    memory: Vec<usize>,
    /// Prefix or directory of temporary files [default: in the system directory]
    #[arg(short = 'T', long = "temp_prefix", value_name = "PREFIX")]
    pub(super) temp_prefix: Option<PathBuf>,
    /// Number of threads [default: all processors]
    #[arg(long, value_name = "N", value_parser = positive_integer)]
    pub(super) threads: Option<usize>,
    /// Start the output with comments about the options
    #[arg(long = "verbose_header")]
    pub(super) verbose_header: bool,

    /// Accepted for compatibility
    #[arg(long = "minimum_block", value_name = "SIZE", value_parser = parse_lmplz_size)]
    minimum_block: Option<usize>,
    /// Accepted for compatibility
    #[arg(long = "block_count", value_name = "N", value_parser = positive_integer)]
    block_count: Option<usize>,
    /// Accepted for compatibility
    #[arg(long = "vocab_estimate", value_name = "N", value_parser = positive_integer)]
    vocab_estimate: Option<usize>,
    /// Accepted for compatibility
    #[arg(long)]
    renumber: bool,
    /// Accepted for compatibility
    #[arg(long = "collapse_values")]
    collapse_values: bool,
}

impl LmplzArgs {
    /// Checks what depends on several options, and returns the smoothing.
    pub(super) fn validate(&self) -> Result<Smoothing, ExitStatus> {
        if self.vocab_pad > 0 && !self.interpolate_unigrams {
            return Err(usage_error::<Self>(
                "--vocab_pad requires --interpolate_unigrams be on",
            ));
        }
        self.smoothing().map_err(usage_error::<Self>)
    }

    /// When several smoothing options are given, the first one checked here wins.
    fn smoothing(&self) -> Result<Smoothing, String> {
        Ok(if let Some(values) = &self.discount_fallback {
            Smoothing::ModifiedKneserNeyEstimatedWithFallback {
                fallback: discount_fallback(values)?,
            }
        } else if self.mkn_estimate_discounts {
            Smoothing::ModifiedKneserNeyEstimated
        } else if self.mkn {
            Smoothing::ModifiedKneserNey {
                discount: DiscountConfig::default(),
            }
        } else if let Some(k) = self.add_k {
            Smoothing::AddK { k }
        } else {
            Smoothing::ModifiedKneserNeyEstimatedWithFallback {
                fallback: DiscountConfig::default(),
            }
        })
    }

    /// `--sort_block` is the same option. The last one counts.
    pub(super) fn memory_budget_bytes(&self) -> Option<usize> {
        self.memory.last().copied()
    }
}

fn finite_positive_number(raw: &str) -> Result<f64, &'static str> {
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err("must be a finite positive number"),
    }
}

fn discount_fallback(values: &[f64]) -> Result<DiscountConfig, String> {
    let mut values = values.to_vec();
    if values.is_empty() {
        values.extend([0.5, 1.0, 1.5]);
    }
    while values.len() < 3 {
        let last = *values.last().expect("fallback values are non-empty");
        values.push(last);
    }
    let fallback = DiscountConfig {
        d1: values[0],
        d2: values[1],
        d3_plus: values[2],
    };
    validate_discount_fallback(fallback)?;
    Ok(fallback)
}

fn validate_discount_fallback(discount: DiscountConfig) -> Result<(), String> {
    if !discount.d1.is_finite() || !(0.0..=1.0).contains(&discount.d1) {
        return Err(format!(
            "--discount_fallback D1 must be finite and in [0, 1], got {}",
            discount.d1
        ));
    }
    if !discount.d2.is_finite() || !(0.0..=2.0).contains(&discount.d2) {
        return Err(format!(
            "--discount_fallback D2 must be finite and in [0, 2], got {}",
            discount.d2
        ));
    }
    if !discount.d3_plus.is_finite() || !(0.0..=3.0).contains(&discount.d3_plus) {
        return Err(format!(
            "--discount_fallback D3+ must be finite and in [0, 3], got {}",
            discount.d3_plus
        ));
    }
    Ok(())
}
