mod args;
mod corpus;
mod output;

use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Write};

use kenlm_build::{
    CountError, CountOptions, EstimateError, ExternalCountConfig, ExternalEstimateConfig,
    Smoothing, SpecialSymbolHandling,
};

use crate::commands::lua_filter::LuaTextFilter;
use crate::commands::shared::{configure_threads, parse_args};
use args::{ExitStatus, LmplzArgs, fail};
use corpus::{CorpusSource, estimate_entries, io_error, stream_arpa};
use output::{create_arpa, smoothing_name, write_header};

/// Sort memory for Kneser-Ney estimation without `-S`.
const DEFAULT_SORT_MEMORY: usize = 1 << 30;

pub fn lmplz_main(args: impl IntoIterator<Item = String>) -> i32 {
    let result = parse_args::<LmplzArgs>(args, "lmplz")
        .and_then(|(program, args)| run(&program, &args, args.validate()?));
    match result {
        Ok(()) => 0,
        Err(status) => status,
    }
}

fn run(program: &str, args: &LmplzArgs, smoothing: Smoothing) -> Result<(), ExitStatus> {
    configure_threads(program, args.threads)?;
    kenlm_build::clear_shutdown_request();
    if let Err(err) = install_lmplz_shutdown_handler() {
        log::warn!("failed to install lmplz shutdown handler: {err}");
    }

    let config = estimate_config(program, args, smoothing)?;
    let mut filter = args
        .text_filter
        .as_deref()
        .map(|path| {
            LuaTextFilter::from_path(path).map_err(|err| {
                fail(
                    program,
                    1,
                    format!("failed to load text filter {path}: {err}"),
                )
            })
        })
        .transpose()?;
    log::info!(
        "starting lmplz: order={} smoothing={} text_path={} text_dir={} text_filter={} arpa_path={} intermediate_path={}",
        args.order,
        smoothing_name(smoothing),
        args.input.path(),
        args.input.directory(),
        args.text_filter.as_deref().unwrap_or(""),
        args.arpa.as_deref().unwrap_or("<stdout>"),
        args.intermediate.as_deref().unwrap_or("")
    );

    if let Some(base) = &args.intermediate {
        write_intermediate(program, args, config, filter.as_mut(), base)
    } else if let Some(path) = &args.arpa {
        log::info!("writing streamed lmplz ARPA output: path={path}");
        let mut output = create_arpa(program, path)?;
        write_streamed(program, args, config, filter.as_mut(), &mut output)
    } else {
        log::info!("writing streamed lmplz ARPA output to stdout");
        write_streamed(
            program,
            args,
            config,
            filter.as_mut(),
            &mut io::stdout().lock(),
        )
    }
}

fn estimate_config(
    program: &str,
    args: &LmplzArgs,
    smoothing: Smoothing,
) -> Result<ExternalEstimateConfig, ExitStatus> {
    let prune_thresholds = if args.prune.is_empty() {
        None
    } else {
        Some(
            kenlm_build::normalize_prune_thresholds(args.order, &args.prune)
                .map_err(|err| fail(program, 2, err))?,
        )
    };
    let parallel_workers = args
        .threads
        .unwrap_or_else(|| rayon::current_num_threads().max(1));
    let temp_prefix = args
        .temp_prefix
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("kenlm-rust-lmplz"));
    let max_count_records = args.memory_budget_bytes().map_or(250_000, |bytes| {
        count_records_for_memory_budget(bytes, parallel_workers)
    });
    let limit_vocab = args
        .limit_vocab_file
        .as_deref()
        .map(|path| {
            read_limit_vocab(path).map_err(|err| {
                fail(
                    program,
                    1,
                    format!("failed to read limit vocab {path}: {err}"),
                )
            })
        })
        .transpose()?;

    Ok(ExternalEstimateConfig {
        order: args.order,
        count_options: CountOptions {
            special_symbols: if args.skip_symbols {
                SpecialSymbolHandling::Skip
            } else {
                SpecialSymbolHandling::Reject
            },
        },
        external_count: ExternalCountConfig::new(temp_prefix, max_count_records)
            .with_max_parallel_merges(parallel_workers)
            .with_memory_bytes(args.memory_budget_bytes().unwrap_or(DEFAULT_SORT_MEMORY)),
        smoothing,
        prune_thresholds,
        limit_vocab,
        interpolate_unigrams: args.interpolate_unigrams,
        vocab_pad: args.vocab_pad,
    })
}

/// Estimates the model and writes ARPA without holding all entries in memory.
fn write_streamed<W: Write>(
    program: &str,
    args: &LmplzArgs,
    config: ExternalEstimateConfig,
    filter: Option<&mut LuaTextFilter>,
    writer: &mut W,
) -> Result<(), ExitStatus> {
    write_header(writer, args, config.smoothing)
        .and_then(|()| CorpusSource::from_args(args).open())
        .map_err(io_error)
        .and_then(|corpus| stream_arpa(corpus, config, filter, writer))
        .map_err(|err| report_estimate_error(program, &err))?;
    log::info!("finished lmplz");
    Ok(())
}

/// Writes KenLM intermediate files, plus an ARPA file when `--arpa` is given.
fn write_intermediate(
    program: &str,
    args: &LmplzArgs,
    config: ExternalEstimateConfig,
    filter: Option<&mut LuaTextFilter>,
    base: &str,
) -> Result<(), ExitStatus> {
    let smoothing = config.smoothing;
    let source = CorpusSource::from_args(args);
    let corpus = source.open().map_err(|err| match source {
        CorpusSource::Text(path) => fail(program, 1, format!("failed to read text {path}: {err}")),
        _ => report_estimate_error(program, &io_error(err)),
    })?;
    let entries = estimate_entries(corpus, config, filter)
        .map_err(|err| report_estimate_error(program, &err))?;
    log::info!("lmplz estimation produced {} entries", entries.len());

    log::info!("writing lmplz intermediate output: base={base}");
    kenlm_interpolate::write_intermediate(base, args.order, &entries).map_err(|err| {
        fail(
            program,
            1,
            format!("failed to write intermediate {base}: {err}"),
        )
    })?;
    let Some(path) = &args.arpa else {
        return Ok(());
    };

    log::info!("writing lmplz ARPA output: path={path}");
    let mut output = create_arpa(program, path)?;
    write_header(&mut output, args, smoothing)
        .map_err(Into::into)
        .and_then(|()| kenlm_core::write_arpa_entries(args.order, entries.iter(), &mut output))
        .map_err(|err| fail(program, 1, format!("failed to write ARPA: {err}")))?;
    log::info!("finished lmplz");
    Ok(())
}

fn report_estimate_error(program: &str, error: &EstimateError) -> ExitStatus {
    match error {
        EstimateError::Count(CountError::Interrupted) => fail(
            program,
            130,
            "interrupted; cleaned up temporary count files",
        ),
        error => fail(program, 1, format!("failed to estimate model: {error}")),
    }
}

#[cfg(unix)]
fn install_lmplz_shutdown_handler() -> io::Result<()> {
    let mut signals = signal_hook::iterator::Signals::new([
        signal_hook::consts::SIGINT,
        signal_hook::consts::SIGTERM,
    ])?;
    std::thread::spawn(move || {
        if let Some(signal) = signals.forever().next() {
            log::warn!("received signal {signal}; terminating lmplz immediately");
            std::process::exit(128 + signal);
        }
    });
    Ok(())
}

/// Elsewhere the default action of the system ends the process.
#[cfg(not(unix))]
fn install_lmplz_shutdown_handler() -> io::Result<()> {
    Ok(())
}

fn read_limit_vocab(path: &str) -> io::Result<BTreeSet<String>> {
    let text = fs::read_to_string(path)?;
    Ok(text
        .lines()
        .flat_map(kenlm_core::split_tokens)
        .map(ToOwned::to_owned)
        .collect())
}

fn count_records_for_memory_budget(bytes: usize, parallel_workers: usize) -> usize {
    bytes
        .saturating_div(64)
        .saturating_div(parallel_workers.max(1))
        .max(1)
}

#[cfg(test)]
mod tests {
    use super::count_records_for_memory_budget;

    #[test]
    fn memory_budget_is_shared_across_workers() {
        assert_eq!(
            count_records_for_memory_budget(64 * 1024 * 1024, 4),
            262_144
        );
        assert_eq!(count_records_for_memory_budget(64, 8), 1);
    }
}
