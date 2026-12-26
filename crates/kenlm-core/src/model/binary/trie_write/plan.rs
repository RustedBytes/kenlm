use crate::model::binary::types::ProbingProbBackoff;
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;
use crate::model::language_model::Model;

/// Tries number words by hash, with `<unk>` first.
#[derive(Debug)]
pub(super) struct TrieWriteVocab<'a> {
    pub(super) words_by_id: Vec<&'a str>,
    pub(super) sorted_hashes: Vec<u64>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TrieWriteNode {
    /// The first word of the n-gram. The nodes above have the others.
    pub(super) word: u32,
    pub(super) prob: f32,
    pub(super) backoff: f32,
}

#[derive(Debug)]
pub(super) struct TrieWritePlan<'a> {
    pub(super) vocab: TrieWriteVocab<'a>,
    pub(super) counts: Vec<u64>,
    pub(super) unigrams: Vec<ProbingProbBackoff>,
    pub(super) levels: Vec<Vec<TrieWriteNode>>,
    pub(super) child_starts: Vec<Vec<u64>>,
}

pub(super) fn build_trie_plan(model: &Model) -> Result<TrieWritePlan<'_>> {
    let (vocab, trie_ids) = build_trie_vocab(model);
    let mut unigrams = vec![
        ProbingProbBackoff {
            prob: model.unknown_missing_logprob,
            backoff: 0.0,
        };
        vocab.words_by_id.len()
    ];
    for (ids, entry) in model.ngrams.known(1) {
        unigrams[trie_ids[ids[0] as usize] as usize] = ProbingProbBackoff {
            prob: entry.prob,
            backoff: entry.backoff_or_zero(),
        };
    }

    let mut counts = vec![vocab.words_by_id.len() as u64];
    let mut levels = vec![Vec::new(); 2];
    let mut child_starts = vec![Vec::new()];
    let mut parents = (0..vocab.words_by_id.len() as u32).collect::<Vec<_>>();
    for order in 2..=model.order {
        let level = build_level(model, order, &trie_ids, &parents)?;
        counts.push(level.nodes.len() as u64);
        levels.push(level.nodes);
        child_starts.push(level.starts);
        parents = level.reversed;
    }

    Ok(TrieWritePlan {
        vocab,
        counts,
        unigrams,
        levels,
        child_starts,
    })
}

struct Level {
    nodes: Vec<TrieWriteNode>,
    /// The first child of every parent, and the number of nodes.
    starts: Vec<u64>,
    /// The words of the nodes, last word first.
    reversed: Vec<u32>,
}

/// Sorts the n-grams of one order by their words from last to first. That puts
/// the children of a node next to each other, in the order of the nodes above.
fn build_level(model: &Model, order: usize, trie_ids: &[u32], parents: &[u32]) -> Result<Level> {
    let mut unsorted = Vec::new();
    let mut weights = Vec::new();
    for (ids, entry) in model.ngrams.known(order) {
        unsorted.extend(ids.iter().rev().map(|id| trie_ids[*id as usize]));
        weights.push((entry.prob, entry.backoff_or_zero()));
    }
    // Two words decide most comparisons without a look at the others.
    let mut rows = Vec::with_capacity(weights.len());
    for (row, words) in unsorted.chunks_exact(order).enumerate() {
        let row = u32::try_from(row).map_err(|_| KenlmError::InvalidBinaryHeader)?;
        rows.push((u64::from(words[0]) << 32 | u64::from(words[1]), row));
    }
    let words = |row: u32| &unsorted[row as usize * order..(row as usize + 1) * order];
    rows.sort_unstable_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| words(left.1)[2..].cmp(&words(right.1)[2..]))
    });

    let mut level = Level {
        nodes: Vec::with_capacity(rows.len()),
        starts: Vec::with_capacity(parents.len() / (order - 1) + 1),
        reversed: Vec::with_capacity(unsorted.len()),
    };
    let mut rows = rows.into_iter().map(|(_, row)| row).peekable();
    for parent in parents.chunks_exact(order - 1) {
        // N-grams without a parent are left out. Only pruned models have them.
        while rows
            .next_if(|row| words(*row)[..order - 1] < *parent)
            .is_some()
        {}
        level.starts.push(level.nodes.len() as u64);
        while let Some(row) = rows.next_if(|row| words(*row)[..order - 1] == *parent) {
            let (prob, backoff) = weights[row as usize];
            level.nodes.push(TrieWriteNode {
                word: words(row)[order - 1],
                prob,
                backoff,
            });
            level.reversed.extend_from_slice(words(row));
        }
    }
    level.starts.push(level.nodes.len() as u64);
    Ok(level)
}

/// Returns the vocabulary and the ids in the trie for those of the model.
fn build_trie_vocab(model: &Model) -> (TrieWriteVocab<'_>, Vec<u32>) {
    let words = model.ngrams.vocabulary_words();
    let mut sorted = (0_u32..)
        .zip(words)
        .skip(1)
        .map(|(id, word)| (murmur_hash64a(word.as_bytes(), 0), word.as_str(), id))
        .collect::<Vec<_>>();
    sorted.sort_unstable();

    let mut trie_ids = vec![0; words.len()];
    let mut words_by_id = Vec::with_capacity(words.len());
    words_by_id.push(words[0].as_str());
    let mut sorted_hashes = Vec::with_capacity(sorted.len());
    for (trie_id, (hash, word, id)) in (1..).zip(sorted) {
        trie_ids[id as usize] = trie_id;
        words_by_id.push(word);
        sorted_hashes.push(hash);
    }
    let vocab = TrieWriteVocab {
        words_by_id,
        sorted_hashes,
    };
    (vocab, trie_ids)
}
