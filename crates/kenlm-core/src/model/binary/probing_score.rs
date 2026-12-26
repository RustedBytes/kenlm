use crate::model::binary::probing_read::{
    probing_combine_word_hash, probing_longest_table_lookup, probing_middle_table_lookup_weights,
    probing_unigram_scored,
};
use crate::model::binary::types::{ProbingBinary, ProbingWeights};
use crate::model::error::{KenlmError, Result};

pub(crate) fn probing_search_bytes(
    probing: &ProbingBinary,
    offset: usize,
    size: usize,
) -> Result<&[u8]> {
    probing
        .bytes
        .get(offset..offset + size)
        .ok_or(KenlmError::InvalidBinaryHeader)
}

fn probing_unigram_from_binary(
    probing: &ProbingBinary,
    word: u32,
) -> Result<(ProbingWeights, bool)> {
    probing_unigram_scored(
        probing_search_bytes(
            probing,
            probing.layout.unigram_offset,
            probing.layout.unigram_size,
        )?,
        word,
        probing.rest,
    )
}

fn probing_middle_from_binary(
    probing: &ProbingBinary,
    order: usize,
    key: u64,
) -> Result<Option<(ProbingWeights, bool)>> {
    let Some((offset, size)) = probing.layout.middle_table_offsets.get(order - 2).copied() else {
        return Ok(None);
    };
    probing_middle_table_lookup_weights(
        probing_search_bytes(probing, offset, size)?,
        key,
        probing.rest,
    )
}

fn probing_longest_from_binary(probing: &ProbingBinary, key: u64) -> Result<Option<f32>> {
    let Some((offset, size)) = probing.layout.longest_table_offset else {
        return Ok(None);
    };
    probing_longest_table_lookup(probing_search_bytes(probing, offset, size)?, key)
}

/// Scores `word` without the backoff of its context.
///
/// `backoffs` receives the backoffs of all matched n-grams by order. They are
/// what scoring the following word needs.
pub(crate) fn probing_score_except_backoff(
    probing: &ProbingBinary,
    order: usize,
    context_rbegin: &[u32],
    word: u32,
    backoffs: &mut Vec<f32>,
) -> Result<(f32, usize)> {
    let (unigram, mut independent_left) = probing_unigram_from_binary(probing, word)?;
    backoffs.clear();
    backoffs.push(unigram.backoff);
    let mut prob = unigram.prob;
    let mut matched = 1usize;
    let mut node = u64::from(word);

    for (idx, context_word) in context_rbegin.iter().enumerate() {
        if independent_left {
            break;
        }
        let candidate_order = idx + 2;
        let key = probing_combine_word_hash(node, *context_word);
        if candidate_order == order {
            if let Some(longest_prob) = probing_longest_from_binary(probing, key)? {
                prob = longest_prob;
                matched = candidate_order;
            }
            break;
        }
        let Some((middle, next_independent_left)) =
            probing_middle_from_binary(probing, candidate_order, key)?
        else {
            break;
        };
        prob = middle.prob;
        backoffs.push(middle.backoff);
        matched = candidate_order;
        independent_left = next_independent_left;
        node = key;
    }

    Ok((prob, matched))
}
