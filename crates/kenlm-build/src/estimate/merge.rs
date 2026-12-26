use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::estimate::chunk::{
    CountChunkReader, CountChunkRecord, cleanup_spilled_count_paths, write_count_record,
};
use crate::estimate::error::CountError;
use crate::estimate::shutdown::shutdown_requested;

pub(crate) const PARALLEL_MERGE_FAN_IN: usize = 64;

pub(crate) fn merge_count_chunks_with<F>(
    paths: &[PathBuf],
    temp_prefix: &Path,
    max_parallel_merges: usize,
    mut callback: F,
) -> Result<(), CountError>
where
    F: FnMut(&[String], u64),
{
    let merge_paths = prepare_parallel_merge(paths, temp_prefix, max_parallel_merges)?;
    let result = merge_count_chunks_streaming(&merge_paths.paths, |ngram, count| {
        callback(ngram, count);
        Ok(())
    });
    cleanup_spilled_count_paths(&merge_paths.intermediate_paths);
    result
}

struct PreparedMergePaths {
    paths: Vec<PathBuf>,
    intermediate_paths: Vec<PathBuf>,
}

fn prepare_parallel_merge(
    paths: &[PathBuf],
    temp_prefix: &Path,
    max_parallel_merges: usize,
) -> Result<PreparedMergePaths, CountError> {
    let parallel_merges = max_parallel_merges
        .max(1)
        .min(rayon::current_num_threads().max(1));
    if paths.len() <= PARALLEL_MERGE_FAN_IN || parallel_merges == 1 {
        return Ok(PreparedMergePaths {
            paths: paths.to_vec(),
            intermediate_paths: Vec::new(),
        });
    }

    let mut current_paths = paths.to_vec();
    let mut intermediate_paths = Vec::new();
    let mut pass = 0usize;

    while current_paths.len() > PARALLEL_MERGE_FAN_IN {
        if shutdown_requested() {
            cleanup_spilled_count_paths(&intermediate_paths);
            return Err(CountError::Interrupted);
        }

        let target_groups = parallel_merges.min(current_paths.len());
        let group_size = current_paths.len().div_ceil(target_groups);
        log::info!(
            "parallel count merge pass {}: merging {} input chunk(s) into {} intermediate chunk(s) with up to {} worker(s)",
            pass,
            current_paths.len(),
            current_paths.len().div_ceil(group_size),
            parallel_merges
        );

        let merge_results = current_paths
            .par_chunks(group_size)
            .enumerate()
            .map(|(group_index, group_paths)| {
                let output_path = parallel_merge_chunk_path(temp_prefix, pass, group_index);
                let result = write_merged_count_chunks(group_paths, &output_path);
                if result.is_err() {
                    let _ = fs::remove_file(&output_path);
                }
                result.map(|()| output_path)
            })
            .collect::<Vec<_>>();

        let mut merged_paths = Vec::with_capacity(merge_results.len());
        for result in merge_results {
            match result {
                Ok(path) => merged_paths.push(path),
                Err(error) => {
                    cleanup_spilled_count_paths(&merged_paths);
                    cleanup_spilled_count_paths(&intermediate_paths);
                    return Err(error);
                }
            }
        }

        if shutdown_requested() {
            cleanup_spilled_count_paths(&merged_paths);
            cleanup_spilled_count_paths(&intermediate_paths);
            return Err(CountError::Interrupted);
        }

        intermediate_paths.extend(merged_paths.iter().cloned());
        current_paths = merged_paths;
        pass += 1;
    }

    Ok(PreparedMergePaths {
        paths: current_paths,
        intermediate_paths,
    })
}

fn parallel_merge_chunk_path(temp_prefix: &Path, pass: usize, group_index: usize) -> PathBuf {
    PathBuf::from(format!(
        "{}.counts.{}.merge.{}.{}",
        temp_prefix.display(),
        std::process::id(),
        pass,
        group_index
    ))
}

fn write_merged_count_chunks(paths: &[PathBuf], output_path: &Path) -> Result<(), CountError> {
    let mut output = fs::File::create(output_path)?;
    merge_count_chunks_streaming(paths, |ngram, count| {
        write_count_record(&mut output, ngram, count)?;
        Ok(())
    })
}

fn merge_count_chunks_streaming<F>(paths: &[PathBuf], mut callback: F) -> Result<(), CountError>
where
    F: FnMut(&[String], u64) -> Result<(), CountError>,
{
    let mut readers = paths
        .iter()
        .map(CountChunkReader::open)
        .collect::<Result<Vec<_>, _>>()?;
    let mut heap = BinaryHeap::<Reverse<CountChunkRecord>>::new();
    for (source, reader) in readers.iter_mut().enumerate() {
        if let Some((ngram, count)) = reader.next_record()? {
            heap.push(Reverse(CountChunkRecord {
                ngram,
                source,
                count,
            }));
        }
    }

    while let Some(Reverse(record)) = heap.pop() {
        if shutdown_requested() {
            return Err(CountError::Interrupted);
        }
        let mut total = record.count;
        let ngram = record.ngram;
        if let Some((next_ngram, next_count)) = readers[record.source].next_record()? {
            heap.push(Reverse(CountChunkRecord {
                ngram: next_ngram,
                source: record.source,
                count: next_count,
            }));
        }

        while let Some(Reverse(next)) = heap.peek() {
            if next.ngram != ngram {
                break;
            }
            let Reverse(next) = heap.pop().expect("peeked heap item exists");
            total += next.count;
            if let Some((next_ngram, next_count)) = readers[next.source].next_record()? {
                heap.push(Reverse(CountChunkRecord {
                    ngram: next_ngram,
                    source: next.source,
                    count: next_count,
                }));
            }
        }
        callback(&ngram, total)?;
    }
    Ok(())
}
