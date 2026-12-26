use crate::estimate::count::CountMap;
use crate::estimate::error::BuildError;

/// Checks pruning thresholds and extends the last one to all higher orders.
///
/// # Errors
///
/// Fails if there are more thresholds than orders or if they decrease.
///
/// ```
/// let thresholds = kenlm_build::normalize_prune_thresholds(4, &[0, 1])?;
/// assert_eq!(thresholds, [0, 1, 1, 1]);
/// # Ok::<_, kenlm_build::BuildError>(())
/// ```
pub fn normalize_prune_thresholds(order: usize, raw: &[u64]) -> Result<Vec<u64>, BuildError> {
    if order == 0 {
        return Err(BuildError::InvalidPruneThreshold { order });
    }
    if raw.len() > order {
        return Err(BuildError::TooManyPruneThresholds {
            order,
            provided: raw.len(),
        });
    }

    for (index, pair) in raw.windows(2).enumerate() {
        if pair[1] < pair[0] {
            return Err(BuildError::DecreasingPruneThreshold {
                previous_order: index + 1,
                previous: pair[0],
                order: index + 2,
                threshold: pair[1],
            });
        }
    }

    let mut thresholds = raw.to_vec();
    let last = thresholds.last().copied().unwrap_or(0);
    thresholds.resize(order, last);
    Ok(thresholds)
}

/// Removes n-grams whose count is not above the threshold of their order.
///
/// Unigrams are always kept, unlike in Kneser-Ney estimation.
pub fn prune_counts(counts: &CountMap, thresholds: &[u64]) -> CountMap {
    counts
        .iter()
        .filter_map(|(ngram, count)| {
            if ngram.len() == 1 {
                return Some((ngram.clone(), *count));
            }

            let threshold = thresholds
                .get(ngram.len().saturating_sub(1))
                .copied()
                .or_else(|| thresholds.last().copied())
                .unwrap_or(0);
            (*count > threshold).then(|| (ngram.clone(), *count))
        })
        .collect()
}
