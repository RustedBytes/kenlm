use std::collections::BTreeSet;
use std::io::{self, BufRead, BufWriter, Write};

use kenlm_core::{NGramEntry, write_arpa_entries};
use rayon::prelude::*;

use crate::estimate::config::{ExternalCountConfig, ExternalEstimateConfig, Smoothing};
use crate::estimate::count::{CountFilter, CountMap};
use crate::estimate::discount::DiscountConfig;
use crate::estimate::error::{BuildError, CountError, EstimateError, core_write_error};
use crate::estimate::external::for_each_external_count_record_filtered;
use crate::estimate::kneser_ney::{DiscountPolicy, Estimates, FullCounts, KneserNeyConfig};
use crate::estimate::prune::prune_counts;

/// Estimates a model and returns its n-grams.
///
/// Prefer [`write_arpa_entries_external`] for large models.
///
/// # Errors
///
/// Fails if reading fails, options are invalid or the corpus is unsuitable.
pub fn estimate_arpa_entries_external<R: BufRead>(
    reader: R,
    config: ExternalEstimateConfig,
) -> Result<Vec<NGramEntry>, EstimateError> {
    log_start("estimating ARPA entries", &config);
    if let Some(discounts) = discount_policy(config.smoothing, config.order)? {
        let entries = kneser_ney_estimates(reader, &config, discounts)?
            .into_entries()
            .map_err(CountError::Io)?;
        log::info!("estimated {} ARPA entries", entries.len());
        return Ok(entries);
    }
    let counts = external_counts(reader, &config)?;
    Ok(arpa_entries(&counts, config.smoothing)?)
}

/// Estimates a model and writes it as ARPA.
///
/// Kneser-Ney smoothing keeps only the vocabulary in memory. MLE and add-k
/// hold all counts.
pub fn write_arpa_entries_external<R: BufRead, W: Write>(
    reader: R,
    config: ExternalEstimateConfig,
    writer: &mut W,
) -> Result<(), EstimateError> {
    log_start("estimating and writing ARPA entries", &config);
    if let Some(discounts) = discount_policy(config.smoothing, config.order)? {
        kneser_ney_estimates(reader, &config, discounts)?.write_arpa(writer)?;
    } else {
        let counts = external_counts(reader, &config)?;
        let entries = arpa_entries(&counts, config.smoothing)?;
        let mut writer = BufWriter::new(writer);
        write_arpa_entries(config.order, entries.iter(), &mut writer).map_err(core_write_error)?;
        writer.flush().map_err(CountError::Io)?;
    }
    log::info!("finished writing ARPA output");
    Ok(())
}

fn log_start(action: &str, config: &ExternalEstimateConfig) {
    log::info!(
        "{action}: order={} smoothing={:?} prune_thresholds={} limit_vocab={}",
        config.order,
        config.smoothing,
        config.prune_thresholds.is_some(),
        config.limit_vocab.as_ref().map_or(0, BTreeSet::len)
    );
}

/// Discounts for Kneser-Ney smoothing, or `None` for the simpler methods.
fn discount_policy(
    smoothing: Smoothing,
    order: usize,
) -> Result<Option<DiscountPolicy>, BuildError> {
    Ok(Some(match smoothing {
        Smoothing::Mle | Smoothing::AddK { .. } => return Ok(None),
        Smoothing::ModifiedKneserNey { discount } => {
            discount.validate()?;
            DiscountPolicy::Fixed(vec![discount; order])
        }
        Smoothing::ModifiedKneserNeyEstimated => DiscountPolicy::Estimated { fallback: None },
        Smoothing::ModifiedKneserNeyEstimatedWithFallback { fallback } => {
            fallback.validate()?;
            DiscountPolicy::Estimated {
                fallback: Some(fallback),
            }
        }
    }))
}

fn kneser_ney_estimates<R: BufRead>(
    reader: R,
    config: &ExternalEstimateConfig,
    discounts: DiscountPolicy,
) -> Result<Estimates, EstimateError> {
    if config.order == 0 {
        return Err(BuildError::EmptyCounts.into());
    }
    FullCounts::from_corpus(
        reader,
        config.order,
        config.count_options,
        &config.external_count,
    )?
    .estimate(&KneserNeyConfig {
        discounts,
        prune_thresholds: config.prune_thresholds.as_deref().unwrap_or_default(),
        limit_vocab: config.limit_vocab.as_ref(),
        interpolate_unigrams: config.interpolate_unigrams,
        vocab_pad: config.vocab_pad,
    })
}

fn external_counts<R: BufRead>(
    reader: R,
    config: &ExternalEstimateConfig,
) -> Result<CountMap, EstimateError> {
    let mut counts = CountMap::new();
    for_each_external_count_record_filtered(
        reader,
        config.order,
        config.count_options,
        &config.external_count,
        CountFilter {
            limit_vocab: config.limit_vocab.as_ref(),
        },
        |ngram, count| {
            counts.insert(ngram.to_vec(), count);
        },
    )?;
    if let Some(thresholds) = &config.prune_thresholds {
        let before = counts.len();
        counts = prune_counts(&counts, thresholds);
        log::info!(
            "pruned n-gram counts: before={before} after={} thresholds={thresholds:?}",
            counts.len()
        );
    }
    Ok(counts)
}

/// Estimates a model without smoothing.
pub fn mle_arpa_entries(counts: &CountMap) -> Vec<NGramEntry> {
    arpa_entries(counts, Smoothing::Mle).expect("MLE smoothing is always valid")
}

/// Estimates a model with add-k smoothing.
///
/// # Errors
///
/// Fails if `k` is not positive.
pub fn add_k_arpa_entries(counts: &CountMap, k: f64) -> Result<Vec<NGramEntry>, BuildError> {
    arpa_entries(counts, Smoothing::AddK { k })
}

/// Estimates a model with Kneser-Ney smoothing and the default discounts.
///
/// # Errors
///
/// Fails if there are no counts.
pub fn modified_kneser_ney_arpa_entries(counts: &CountMap) -> Result<Vec<NGramEntry>, BuildError> {
    arpa_entries(
        counts,
        Smoothing::ModifiedKneserNey {
            discount: DiscountConfig::default(),
        },
    )
}

/// Estimates a model with Kneser-Ney smoothing and estimated discounts.
///
/// # Errors
///
/// Fails if the counts are too few to estimate discounts.
pub fn modified_kneser_ney_estimated_arpa_entries(
    counts: &CountMap,
) -> Result<Vec<NGramEntry>, BuildError> {
    arpa_entries(counts, Smoothing::ModifiedKneserNeyEstimated)
}

/// Estimates a model from counts, as [`count_ngrams`](crate::count_ngrams)
/// returns them.
///
/// # Errors
///
/// Fails if there are no counts or the smoothing options are invalid.
pub fn arpa_entries(
    counts: &CountMap,
    smoothing: Smoothing,
) -> Result<Vec<NGramEntry>, BuildError> {
    let added = match smoothing {
        Smoothing::Mle => 0.0,
        Smoothing::AddK { k } if k.is_finite() && k > 0.0 => k,
        Smoothing::AddK { k } => return Err(BuildError::InvalidAddK { k }),
        _ => return kneser_ney_entries(counts, smoothing),
    };

    let total_unigrams = counts
        .iter()
        .filter_map(|(ngram, count)| (ngram.len() == 1).then_some(*count))
        .sum::<u64>();
    let vocabulary_size = counts.iter().filter(|(ngram, _)| ngram.len() == 1).count();

    log::info!(
        "MLE/add-k setup: total_unigrams={}, vocabulary_size={}, count_records={}",
        total_unigrams,
        vocabulary_size,
        counts.len()
    );
    log::info!(
        "MLE/add-k scoring: computing {} ARPA entries in parallel",
        counts.len()
    );
    let entries: Vec<NGramEntry> = counts
        .iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(ngram, count)| {
            let denominator = if ngram.len() == 1 {
                total_unigrams
            } else {
                let context = ngram[..ngram.len() - 1].to_vec();
                counts.get(&context).copied().unwrap_or(*count)
            };
            let probability = (*count as f64 + added)
                / (denominator.max(1) as f64 + added * vocabulary_size.max(1) as f64);
            NGramEntry {
                words: ngram.clone(),
                log_prob: probability.log10() as f32,
                backoff: None,
            }
        })
        .collect();
    log::info!("MLE/add-k scoring: computed {} ARPA entries", entries.len());
    Ok(entries)
}

fn kneser_ney_entries(
    counts: &CountMap,
    smoothing: Smoothing,
) -> Result<Vec<NGramEntry>, BuildError> {
    let order = counts.keys().map(Vec::len).max().unwrap_or(0);
    if order == 0 {
        return Err(BuildError::EmptyCounts);
    }
    let Some(discounts) = discount_policy(smoothing, order)? else {
        return Err(BuildError::EmptyCounts);
    };
    entries_from_counts(
        counts,
        &KneserNeyConfig {
            discounts,
            prune_thresholds: &[],
            limit_vocab: None,
            interpolate_unigrams: true,
            vocab_pad: 0,
        },
    )
}

pub(crate) fn entries_from_counts(
    counts: &CountMap,
    config: &KneserNeyConfig<'_>,
) -> Result<Vec<NGramEntry>, BuildError> {
    let order = counts.keys().map(Vec::len).max().unwrap_or(0).max(1);
    // The counts are in memory already, so there is no point in spilling.
    let external = ExternalCountConfig::new(std::env::temp_dir().join("kenlm"), usize::MAX);
    let io_error = |error: io::Error| BuildError::Io { kind: error.kind() };
    FullCounts::from_count_map(counts, order, &external)
        .map_err(io_error)?
        .estimate(config)
        .map_err(|error| match error {
            EstimateError::Build(error) => error,
            EstimateError::Count(CountError::Io(error)) => io_error(error),
            EstimateError::Count(_) => BuildError::Io {
                kind: io::ErrorKind::Interrupted,
            },
        })?
        .into_entries()
        .map_err(io_error)
}
