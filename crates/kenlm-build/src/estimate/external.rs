use std::fs;
use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

use crate::estimate::chunk::{
    CountChunkBuilder, cleanup_spilled_count_paths, write_compact_count_chunk,
};
use crate::estimate::config::{CountOptions, ExternalCountConfig};
use crate::estimate::count::{CountFilter, CountMap};
use crate::estimate::error::CountError;
use crate::estimate::merge::merge_count_chunks_with;
use crate::estimate::shutdown::shutdown_requested;
use crate::estimate::tokenize::for_each_sentence_token;

/// Like [`count_ngrams_with_options`](crate::count_ngrams_with_options), but
/// sorts in temporary files. The result is still held in memory.
///
/// # Errors
///
/// Fails if reading fails, temporary files cannot be used or the corpus has
/// rejected symbols.
pub fn count_ngrams_external_with_options<R: BufRead>(
    reader: R,
    order: usize,
    options: CountOptions,
    config: &ExternalCountConfig,
) -> Result<CountMap, CountError> {
    let mut counts = CountMap::new();
    for_each_external_count_record(reader, order, options, config, |ngram, count| {
        counts.insert(ngram.to_vec(), count);
    })?;
    Ok(counts)
}

/// Counts n-grams with temporary files and calls `callback` for each, without
/// holding all counts in memory.
///
/// # Errors
///
/// Fails if reading fails, temporary files cannot be used or the corpus has
/// rejected symbols.
pub fn for_each_external_count_record<R, F>(
    reader: R,
    order: usize,
    options: CountOptions,
    config: &ExternalCountConfig,
    callback: F,
) -> Result<(), CountError>
where
    R: BufRead,
    F: FnMut(&[String], u64),
{
    for_each_external_count_record_filtered(
        reader,
        order,
        options,
        config,
        CountFilter { limit_vocab: None },
        callback,
    )
}

pub(crate) fn for_each_external_count_record_filtered<R, F>(
    reader: R,
    order: usize,
    options: CountOptions,
    config: &ExternalCountConfig,
    filter: CountFilter<'_>,
    mut callback: F,
) -> Result<(), CountError>
where
    R: BufRead,
    F: FnMut(&[String], u64),
{
    log::info!(
        "counting n-grams externally: order={} max_records_in_memory={} parallel_spills={} temp_prefix={}",
        order,
        config.max_records_in_memory,
        rayon::current_num_threads(),
        config.temp_prefix.display()
    );
    let chunk_paths = spill_count_runs(reader, order, options, config, filter)?;
    log::info!("merging {} spilled count chunk(s)", chunk_paths.len());
    let result = merge_count_chunks_with(
        &chunk_paths,
        &config.temp_prefix,
        config.max_parallel_merges,
        |ngram, count| {
            callback(ngram, count);
        },
    );
    cleanup_spilled_count_paths(&chunk_paths);
    log::info!("finished external n-gram counting");
    result
}

fn spill_count_runs<R: BufRead>(
    reader: R,
    order: usize,
    options: CountOptions,
    config: &ExternalCountConfig,
    filter: CountFilter<'_>,
) -> Result<Vec<PathBuf>, CountError> {
    if order == 0 {
        return Ok(Vec::new());
    }

    let mut chunk = CountChunkBuilder::with_capacity(config.max_records_in_memory);
    let mut chunk_paths = Vec::<Option<PathBuf>>::new();
    let mut next_chunk_index = 0usize;
    let mut in_flight = 0usize;
    let parallel_spills = rayon::current_num_threads().max(1);
    let (tx, rx) = mpsc::channel();

    for (line_index, line) in reader.lines().enumerate() {
        if shutdown_requested() {
            return finish_spill_count_error(
                &rx,
                &mut chunk_paths,
                &mut in_flight,
                CountError::Interrupted,
            );
        }
        let line = match line {
            Ok(line) => line,
            Err(error) => {
                return finish_spill_count_error(
                    &rx,
                    &mut chunk_paths,
                    &mut in_flight,
                    CountError::Io(error),
                );
            }
        };
        let mut tokens = Vec::<&str>::new();
        if let Err(error) =
            for_each_sentence_token(&line, options, line_index + 1, |token| tokens.push(token))
        {
            return finish_spill_count_error(&rx, &mut chunk_paths, &mut in_flight, error);
        }
        for start in 0..tokens.len() {
            let max_len = order.min(tokens.len() - start);
            for len in 1..=max_len {
                if shutdown_requested() {
                    return finish_spill_count_error(
                        &rx,
                        &mut chunk_paths,
                        &mut in_flight,
                        CountError::Interrupted,
                    );
                }
                if filter.accepts_tokens(&tokens[start..start + len]) {
                    chunk.push(&tokens[start..start + len]);
                }
                if chunk.len() >= config.max_records_in_memory {
                    spawn_spill_count_chunk(
                        &tx,
                        &config.temp_prefix,
                        next_chunk_index,
                        std::mem::replace(
                            &mut chunk,
                            CountChunkBuilder::with_capacity(config.max_records_in_memory),
                        ),
                    );
                    next_chunk_index += 1;
                    in_flight += 1;
                    if in_flight >= parallel_spills {
                        if let Err(error) = receive_spilled_count_chunk(&rx, &mut chunk_paths) {
                            in_flight = in_flight.saturating_sub(1);
                            return finish_spill_count_error(
                                &rx,
                                &mut chunk_paths,
                                &mut in_flight,
                                error,
                            );
                        }
                        in_flight -= 1;
                    }
                }
            }
        }
    }
    if !chunk.is_empty() {
        spawn_spill_count_chunk(&tx, &config.temp_prefix, next_chunk_index, chunk);
        in_flight += 1;
    }
    while in_flight > 0 {
        if let Err(error) = receive_spilled_count_chunk(&rx, &mut chunk_paths) {
            in_flight = in_flight.saturating_sub(1);
            return finish_spill_count_error(&rx, &mut chunk_paths, &mut in_flight, error);
        }
        in_flight -= 1;
    }

    Ok(chunk_paths.into_iter().flatten().collect())
}

fn spawn_spill_count_chunk(
    tx: &mpsc::Sender<Result<(usize, PathBuf), CountError>>,
    temp_prefix: &Path,
    chunk_index: usize,
    chunk: CountChunkBuilder,
) {
    let tx = tx.clone();
    let temp_prefix = temp_prefix.to_path_buf();
    rayon::spawn(move || {
        let result =
            spill_count_chunk(&temp_prefix, chunk_index, chunk).map(|path| (chunk_index, path));
        let _ = tx.send(result);
    });
}

fn receive_spilled_count_chunk(
    rx: &mpsc::Receiver<Result<(usize, PathBuf), CountError>>,
    chunk_paths: &mut Vec<Option<PathBuf>>,
) -> Result<(), CountError> {
    let (chunk_index, path) = rx.recv().map_err(|error| {
        CountError::Io(io::Error::other(format!(
            "count spill worker stopped before reporting a chunk: {error}"
        )))
    })??;
    if chunk_paths.len() <= chunk_index {
        chunk_paths.resize_with(chunk_index + 1, || None);
    }
    chunk_paths[chunk_index] = Some(path);
    Ok(())
}

fn finish_spill_count_error(
    rx: &mpsc::Receiver<Result<(usize, PathBuf), CountError>>,
    chunk_paths: &mut Vec<Option<PathBuf>>,
    in_flight: &mut usize,
    error: CountError,
) -> Result<Vec<PathBuf>, CountError> {
    while *in_flight > 0 {
        let _ = receive_spilled_count_chunk(rx, chunk_paths);
        *in_flight -= 1;
    }
    cleanup_spilled_count_paths(chunk_paths.iter().flatten());
    Err(error)
}

fn spill_count_chunk(
    temp_prefix: &Path,
    chunk_index: usize,
    mut chunk: CountChunkBuilder,
) -> Result<PathBuf, CountError> {
    chunk.sort();
    let path = PathBuf::from(format!(
        "{}.counts.{}.{}",
        temp_prefix.display(),
        std::process::id(),
        chunk_index
    ));
    match write_compact_count_chunk(&path, &chunk) {
        Ok(()) => {
            log::info!("spilled count chunk {} to {}", chunk_index, path.display());
            Ok(path)
        }
        Err(error) => {
            let _ = fs::remove_file(&path);
            Err(error)
        }
    }
}
