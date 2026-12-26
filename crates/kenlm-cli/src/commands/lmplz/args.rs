use std::path::PathBuf;

use clap::{Arg, ArgAction, ArgMatches, Command};
use kenlm_build::{DiscountConfig, Smoothing};

use crate::commands::shared::{parse_lmplz_size, string_arg, string_values};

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

#[derive(Debug)]
pub(super) struct LmplzArgs {
    pub(super) order: usize,
    pub(super) smoothing: Smoothing,
    pub(super) prune_thresholds: Vec<u64>,
    pub(super) skip_symbols: bool,
    pub(super) verbose_header: bool,
    pub(super) text_path: Option<String>,
    pub(super) text_dir: Option<String>,
    pub(super) text_field: Option<String>,
    pub(super) text_filter_path: Option<String>,
    pub(super) limit_vocab_path: Option<String>,
    pub(super) arpa_path: Option<String>,
    pub(super) intermediate_path: Option<String>,
    pub(super) temp_prefix: PathBuf,
    pub(super) memory_budget_bytes: Option<usize>,
    pub(super) threads: Option<usize>,
    pub(super) interpolate_unigrams: bool,
    pub(super) vocab_pad: u64,
}

impl LmplzArgs {
    /// Parses the command line. `Err` holds the exit status, which is 0 when
    /// only the usage text was requested.
    pub(super) fn parse(program: &str, args: &[String]) -> Result<Self, ExitStatus> {
        let matches = lmplz_command().try_get_matches_from(args).map_err(|err| {
            eprintln!("{err}");
            lmplz_usage(program);
            2
        })?;
        if matches.get_flag("help") {
            lmplz_usage(program);
            return Err(0);
        }
        if let Some(mut extra) = matches.get_many::<String>("extra")
            && extra.next().is_some()
        {
            if matches.contains_id("discount-fallback") {
                eprintln!("{program}: --discount_fallback accepts at most three values");
            } else {
                lmplz_usage(program);
            }
            return Err(2);
        }

        let order = positive_integer(program, &matches, "order", "order")?;
        let threads = positive_integer(program, &matches, "threads", "--threads")?;
        let smoothing = parse_smoothing(program, &matches)?;
        let interpolate_unigrams = match matches.get_one::<String>("interpolate-unigrams") {
            Some(raw) => parse_lmplz_bool(raw)
                .ok_or_else(|| fail(program, 2, "--interpolate_unigrams must be boolean"))?,
            None => true,
        };
        let prune_thresholds = string_values(&matches, "prune")
            .iter()
            .map(|raw| {
                raw.parse::<u64>()
                    .map_err(|_| fail(program, 2, format!("invalid --prune threshold {raw}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let temp_prefix = matches.get_one::<String>("temp-prefix").map_or_else(
            || std::env::temp_dir().join("kenlm-rust-lmplz"),
            PathBuf::from,
        );

        // C++ pipeline sizing flags are validated but otherwise ignored.
        if let Some(raw) = matches.get_one::<String>("minimum-block") {
            parse_lmplz_size(raw).map_err(|message| fail(program, 2, message))?;
        }
        positive_integer(program, &matches, "block-count", "--block_count")?;
        positive_integer(program, &matches, "vocab-estimate", "--vocab_estimate")?;

        let vocab_pad = match matches.get_one::<String>("vocab-pad") {
            Some(raw) => raw
                .parse::<u64>()
                .map_err(|_| fail(program, 2, "--vocab_pad must be an integer"))?,
            None => 0,
        };
        let memory_budget_bytes = string_values(&matches, "memory")
            .last()
            .map(|raw| parse_lmplz_size(raw).map_err(|message| fail(program, 2, message)))
            .transpose()?;
        let Some(order) = order else {
            lmplz_usage(program);
            return Err(2);
        };

        Ok(Self {
            order,
            smoothing,
            prune_thresholds,
            skip_symbols: matches.get_flag("skip-symbols"),
            verbose_header: matches.get_flag("verbose-header"),
            text_path: string_arg(&matches, "text"),
            text_dir: string_arg(&matches, "text-dir"),
            text_field: string_arg(&matches, "text-field"),
            text_filter_path: string_arg(&matches, "text-filter"),
            limit_vocab_path: string_arg(&matches, "limit-vocab-file"),
            arpa_path: string_arg(&matches, "arpa"),
            intermediate_path: string_arg(&matches, "intermediate"),
            temp_prefix,
            memory_budget_bytes,
            threads,
            interpolate_unigrams,
            vocab_pad,
        })
    }

    /// Rejects combinations of individually valid options.
    pub(super) fn validate(&self, program: &str) -> Result<(), ExitStatus> {
        let message = if self.vocab_pad > 0 && !self.interpolate_unigrams {
            "--vocab_pad requires --interpolate_unigrams be on"
        } else if self.text_path.is_some() && self.text_dir.is_some() {
            "use only one of --text or --text_dir"
        } else if self.text_dir.is_some() && self.text_field.is_none() {
            "--text_dir requires --text_field"
        } else if self.text_dir.is_none() && self.text_field.is_some() {
            "--text_field requires --text_dir"
        } else {
            return Ok(());
        };
        Err(fail(program, 2, message))
    }
}

fn lmplz_command() -> Command {
    Command::new("lmplz")
        .disable_help_flag(true)
        .arg(Arg::new("order").short('o').long("order").num_args(1))
        .arg(
            Arg::new("add-k")
                .long("add-k")
                .num_args(1)
                .allow_hyphen_values(true),
        )
        .arg(
            Arg::new("mkn")
                .long("mkn")
                .alias("modified-kneser-ney")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("mkn-estimate-discounts")
                .long("mkn-estimate-discounts")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("discount-fallback")
                .long("discount_fallback")
                .num_args(0..=3)
                .allow_negative_numbers(true),
        )
        .arg(
            Arg::new("skip-symbols")
                .long("skip_symbols")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("interpolate-unigrams")
                .long("interpolate_unigrams")
                .num_args(0..=1)
                .default_missing_value("1"),
        )
        .arg(Arg::new("prune").long("prune").num_args(1..))
        .arg(Arg::new("text").long("text").num_args(1))
        .arg(Arg::new("text-dir").long("text_dir").num_args(1))
        .arg(Arg::new("text-field").long("text_field").num_args(1))
        .arg(Arg::new("text-filter").long("text_filter").num_args(1))
        .arg(Arg::new("arpa").long("arpa").num_args(1))
        .arg(Arg::new("intermediate").long("intermediate").num_args(1))
        .arg(Arg::new("threads").long("threads").num_args(1))
        .arg(
            Arg::new("limit-vocab-file")
                .long("limit_vocab_file")
                .num_args(1),
        )
        .arg(
            Arg::new("verbose-header")
                .long("verbose_header")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("temp-prefix")
                .short('T')
                .long("temp_prefix")
                .num_args(1),
        )
        .arg(Arg::new("minimum-block").long("minimum_block").num_args(1))
        .arg(Arg::new("block-count").long("block_count").num_args(1))
        .arg(
            Arg::new("vocab-estimate")
                .long("vocab_estimate")
                .num_args(1),
        )
        .arg(Arg::new("vocab-pad").long("vocab_pad").num_args(1))
        .arg(
            Arg::new("renumber")
                .long("renumber")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("collapse-values")
                .long("collapse_values")
                .action(ArgAction::SetTrue),
        )
        .arg(
            Arg::new("memory")
                .short('S')
                .long("memory")
                .alias("sort_block")
                .num_args(1)
                .action(ArgAction::Append),
        )
        .arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .action(ArgAction::SetTrue),
        )
        .arg(Arg::new("extra").num_args(0..).allow_hyphen_values(true))
}

fn positive_integer(
    program: &str,
    matches: &ArgMatches,
    id: &str,
    label: &str,
) -> Result<Option<usize>, ExitStatus> {
    let Some(raw) = matches.get_one::<String>(id) else {
        return Ok(None);
    };
    match raw.parse::<usize>() {
        Ok(value) if value > 0 => Ok(Some(value)),
        _ => Err(fail(
            program,
            2,
            format!("{label} must be a positive integer"),
        )),
    }
}

/// When several smoothing options are given, the last one checked here wins.
fn parse_smoothing(program: &str, matches: &ArgMatches) -> Result<Smoothing, ExitStatus> {
    let mut smoothing = Smoothing::ModifiedKneserNeyEstimatedWithFallback {
        fallback: DiscountConfig::default(),
    };
    if let Some(raw) = matches.get_one::<String>("add-k") {
        match raw.parse::<f64>() {
            Ok(k) if k.is_finite() && k > 0.0 => smoothing = Smoothing::AddK { k },
            _ => {
                return Err(fail(program, 2, "--add-k must be a finite positive number"));
            }
        }
    }
    if matches.get_flag("mkn") {
        smoothing = Smoothing::ModifiedKneserNey {
            discount: DiscountConfig::default(),
        };
    }
    if matches.get_flag("mkn-estimate-discounts") {
        smoothing = Smoothing::ModifiedKneserNeyEstimated;
    }
    if matches.contains_id("discount-fallback") {
        let fallback = parse_discount_fallback_values(&string_values(matches, "discount-fallback"))
            .map_err(|message| fail(program, 2, message))?;
        smoothing = Smoothing::ModifiedKneserNeyEstimatedWithFallback { fallback };
    }
    Ok(smoothing)
}

fn parse_lmplz_bool(raw: &str) -> Option<bool> {
    match raw {
        "1" | "true" | "True" | "TRUE" | "yes" | "on" => Some(true),
        "0" | "false" | "False" | "FALSE" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn parse_discount_fallback_values(raw_values: &[String]) -> Result<DiscountConfig, String> {
    if raw_values.len() > 3 {
        return Err("--discount_fallback accepts at most three values".to_owned());
    }
    let mut values = raw_values
        .iter()
        .map(|raw| {
            raw.parse::<f64>()
                .map_err(|_| format!("invalid --discount_fallback value {raw}"))
        })
        .collect::<Result<Vec<_>, _>>()?;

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

fn lmplz_usage(program: &str) {
    eprintln!(
        "usage: {program} -o ORDER [--add-k K | --mkn | --mkn-estimate-discounts | --discount_fallback [D1 [D2 [D3+]]]] [--threads N] [--interpolate_unigrams [0|1]] [--prune COUNT...] [--limit_vocab_file VOCAB] [--skip_symbols] [--verbose_header] [--text_filter SCRIPT] [-T TEMP_PREFIX] [-S MEMORY] [--sort_block SIZE] [--minimum_block SIZE] [--block_count N] [--vocab_estimate N] [--vocab_pad N] [--renumber] [--collapse_values] [--text CORPUS | --text_dir DIR --text_field FIELD] [--arpa MODEL] [--intermediate BASE] < corpus > model.arpa"
    );
    eprintln!(
        "Rust lmplz uses external spill/sort counting and emits Modified Kneser-Ney ARPA by default. -S/--sort_block bounds sort memory; the vocabulary comes on top. --text_filter runs a Piccolo Lua function for each corpus row before counting. --text_dir reads .jsonl, .ndjson, and .parquet files from FIELD. Some C++ pipeline sizing flags are accepted as compatibility no-ops."
    );
}
