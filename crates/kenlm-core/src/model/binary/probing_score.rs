use crate::model::binary::probing_read::{
    decode_stored_prob_bits, probing_combine_word_hash, probing_independent_left,
};
use crate::model::binary::shared::{
    PROBING_LONGEST_ENTRY_SIZE, PROBING_MIDDLE_ENTRY_SIZE, PROBING_PROB_BACKOFF_SIZE,
    PROBING_REST_WEIGHTS_SIZE, REST_PROBING_MIDDLE_ENTRY_SIZE, read_f32, read_u32,
};
use crate::model::binary::types::{HashedTable, ProbingBinary};
use crate::model::error::{KenlmError, Result};

struct Weights {
    prob: f32,
    backoff: f32,
    independent_left: bool,
}

impl Weights {
    /// Rest costs may follow, but scoring does not need them.
    fn read(bytes: &[u8], offset: usize) -> Option<Self> {
        let prob = read_u32(bytes, offset)?;
        Some(Self {
            prob: decode_stored_prob_bits(prob),
            backoff: read_f32(bytes, offset + 4)?,
            independent_left: probing_independent_left(prob),
        })
    }
}

fn unigram(probing: &ProbingBinary, word: u32) -> Option<Weights> {
    let size = if probing.rest {
        PROBING_REST_WEIGHTS_SIZE
    } else {
        PROBING_PROB_BACKOFF_SIZE
    };
    let table = probing.bytes.get(probing.unigrams.clone())?;
    Weights::read(table, word as usize * size)
}

fn middle(probing: &ProbingBinary, table: &HashedTable, key: u64) -> Option<Weights> {
    let bytes = probing.bytes.get(table.range.clone())?;
    if probing.rest {
        let entry = table
            .buckets
            .find::<REST_PROBING_MIDDLE_ENTRY_SIZE>(bytes, key)?;
        Weights::read(entry, 8)
    } else {
        let entry = table
            .buckets
            .find::<PROBING_MIDDLE_ENTRY_SIZE>(bytes, key)?;
        Weights::read(entry, 8)
    }
}

fn longest(probing: &ProbingBinary, key: u64) -> Option<f32> {
    let table = probing.longest.as_ref()?;
    let bytes = probing.bytes.get(table.range.clone())?;
    let entry = table
        .buckets
        .find::<PROBING_LONGEST_ENTRY_SIZE>(bytes, key)?;
    read_u32(entry, 8).map(decode_stored_prob_bits)
}

/// Scores `word` without the backoff of its context.
///
/// `backoffs` receives the backoffs of all matched n-grams by order. They are
/// what scoring the following word needs.
pub(crate) fn probing_score_except_backoff(
    probing: &ProbingBinary,
    order: usize,
    context_rbegin: impl Iterator<Item = u32>,
    word: u32,
    backoffs: &mut Vec<f32>,
) -> Result<(f32, usize)> {
    let mut weights = unigram(probing, word).ok_or(KenlmError::InvalidBinaryHeader)?;
    backoffs.clear();
    backoffs.push(weights.backoff);
    let mut key = u64::from(word);

    for (context_word, candidate_order) in context_rbegin.zip(2..) {
        if weights.independent_left {
            break;
        }
        key = probing_combine_word_hash(key, context_word);
        if candidate_order == order {
            if let Some(prob) = longest(probing, key) {
                return Ok((prob, order));
            }
            break;
        }
        let found = probing
            .middle
            .get(candidate_order - 2)
            .and_then(|table| middle(probing, table, key));
        let Some(found) = found else {
            break;
        };
        weights = found;
        backoffs.push(weights.backoff);
    }

    Ok((weights.prob, backoffs.len()))
}
