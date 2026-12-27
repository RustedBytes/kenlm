//! Contexts that pruned ARPA files lack.
//!
//! Binary files find an n-gram through the one without its first word. Pruned
//! ARPA files may lack that one, so it is added as a blank, as C++ KenLM does:
//! its probability is that of backing off and its backoff is 0, so every score
//! stays the same.

use std::collections::BTreeSet;

use crate::model::entry::Entry;
use crate::model::language_model::Model;

/// The blanks of a model by order, from bigrams on, sorted by word ids.
pub(crate) struct Blanks(Vec<Vec<(Vec<u32>, Entry)>>);

impl Blanks {
    pub(crate) fn of(model: &Model) -> Self {
        let tables = &model.ngrams;
        let mut missing = vec![BTreeSet::new(); model.order.saturating_sub(1)];
        // Only pruned models have n-grams without the one shorter by a word,
        // and if all have it, they have every shorter one.
        let has_orphans = (3..=model.order).any(|order| {
            tables
                .known(order)
                .any(|(ids, _)| tables.get(&ids[1..]).is_none())
        });
        if has_orphans {
            for order in 3..=model.order {
                for (ids, _) in tables.known(order) {
                    for start in 1..order - 1 {
                        let context = &ids[start..];
                        if tables.get(context).is_none() {
                            missing[context.len() - 2].insert(context.to_vec());
                        }
                    }
                }
            }
        }
        Self(
            missing
                .into_iter()
                .map(|ids| {
                    ids.into_iter()
                        .map(|ids| {
                            let prob = backed_off(model, &ids);
                            (ids, Entry::new(prob, Some(0.0)))
                        })
                        .collect()
                })
                .collect(),
        )
    }

    /// The blanks of one order.
    pub(crate) fn order(&self, order: usize) -> &[(Vec<u32>, Entry)] {
        order
            .checked_sub(2)
            .and_then(|index| self.0.get(index))
            .map_or(&[], Vec::as_slice)
    }
}

/// The probability of the last word after the others, by backing off.
fn backed_off(model: &Model, ids: &[u32]) -> f32 {
    let tables = &model.ngrams;
    if let Some(entry) = tables.get(ids) {
        return entry.prob;
    }
    match ids.split_first() {
        Some((_, lower)) if !lower.is_empty() => {
            let backoff = tables
                .get(&ids[..ids.len() - 1])
                .map_or(0.0, Entry::backoff_or_zero);
            backoff + backed_off(model, lower)
        }
        _ => model.unknown_missing_logprob,
    }
}
