use std::collections::HashMap;

use crate::model::binary::types::ProbingProbBackoff;
use crate::model::error::{KenlmError, Result};
use crate::model::io_util::murmur_hash64a;
use crate::model::language_model::Model;

#[derive(Clone, Debug)]
pub(super) struct TrieWriteVocab {
    pub(super) words_by_id: Vec<String>,
    pub(super) ids: HashMap<String, u32>,
    pub(super) sorted_hashes: Vec<u64>,
}

#[derive(Clone, Debug)]
pub(super) struct TrieWriteNode {
    pub(super) rev_words: Vec<u32>,
    pub(super) prob: f32,
    pub(super) backoff: f32,
    pub(super) parent_index: usize,
}

#[derive(Clone, Debug)]
pub(super) struct TrieWritePlan {
    pub(super) vocab: TrieWriteVocab,
    pub(super) counts: Vec<u64>,
    pub(super) unigrams: Vec<ProbingProbBackoff>,
    pub(super) levels: Vec<Vec<TrieWriteNode>>,
    pub(super) child_starts: Vec<Vec<u64>>,
}

pub(super) fn build_trie_plan(model: &Model) -> Result<TrieWritePlan> {
    let vocab = build_trie_vocab(model)?;
    let mut unigrams = vec![
        ProbingProbBackoff {
            prob: model.unknown_missing_logprob,
            backoff: 0.0,
        };
        vocab.words_by_id.len()
    ];
    for (word, id) in &vocab.ids {
        if let Some(entry) = model.entries.get(std::slice::from_ref(word)) {
            unigrams[*id as usize] = ProbingProbBackoff {
                prob: entry.prob,
                backoff: entry.backoff_or_zero(),
            };
        }
    }

    let mut raw_levels = vec![Vec::<TrieWriteNode>::new(); model.order + 1];
    for (words, entry) in &model.entries {
        if words.len() < 2 || words.len() > model.order {
            continue;
        }
        let mut rev_words = Vec::with_capacity(words.len());
        let mut known = true;
        for word in words.iter().rev() {
            if let Some(id) = vocab.ids.get(word) {
                rev_words.push(*id);
            } else {
                known = false;
                break;
            }
        }
        if known {
            raw_levels[words.len()].push(TrieWriteNode {
                rev_words,
                prob: entry.prob,
                backoff: entry.backoff_or_zero(),
                parent_index: 0,
            });
        }
    }

    let mut levels = vec![Vec::<TrieWriteNode>::new(); model.order + 1];
    let mut node_maps = vec![HashMap::<Vec<u32>, usize>::new(); model.order + 1];
    let mut child_starts = vec![Vec::<u64>::new(); model.order + 1];

    for level in 2..=model.order {
        let previous_count = if level == 2 {
            vocab.words_by_id.len()
        } else {
            levels[level - 1].len()
        };
        let mut nodes = Vec::new();
        for mut node in raw_levels[level].drain(..) {
            let parent_index = if level == 2 {
                node.rev_words[0] as usize
            } else {
                let parent = node.rev_words[..level - 1].to_vec();
                let Some(parent_index) = node_maps[level - 1].get(&parent).copied() else {
                    continue;
                };
                parent_index
            };
            node.parent_index = parent_index;
            nodes.push(node);
        }
        nodes.sort_by(|left, right| {
            left.parent_index
                .cmp(&right.parent_index)
                .then_with(|| left.rev_words[level - 1].cmp(&right.rev_words[level - 1]))
        });
        let mut starts = vec![0_u64; previous_count + 1];
        let mut cursor = 0usize;
        for (parent, start) in starts.iter_mut().take(previous_count).enumerate() {
            *start = cursor as u64;
            while cursor < nodes.len() && nodes[cursor].parent_index == parent {
                cursor += 1;
            }
        }
        starts[previous_count] = cursor as u64;
        for (index, node) in nodes.iter().enumerate() {
            node_maps[level].insert(node.rev_words.clone(), index);
        }
        child_starts[level - 1] = starts;
        levels[level] = nodes;
    }

    let mut counts = vec![0_u64; model.order];
    counts[0] = vocab.words_by_id.len() as u64;
    for level in 2..=model.order {
        counts[level - 1] = levels[level].len() as u64;
    }

    Ok(TrieWritePlan {
        vocab,
        counts,
        unigrams,
        levels,
        child_starts,
    })
}

fn build_trie_vocab(model: &Model) -> Result<TrieWriteVocab> {
    let mut non_unk = model
        .vocab
        .sorted_indices()
        .into_iter()
        .filter(|(word, _)| word.as_str() != "<unk>")
        .map(|(word, _)| (murmur_hash64a(word.as_bytes(), 0), word.clone()))
        .collect::<Vec<_>>();
    non_unk.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));

    let mut words_by_id = Vec::with_capacity(non_unk.len() + 1);
    words_by_id.push("<unk>".to_owned());
    let mut ids = HashMap::new();
    ids.insert("<unk>".to_owned(), 0);
    let mut sorted_hashes = Vec::with_capacity(non_unk.len());
    for (hash, word) in non_unk {
        let id = words_by_id.len() as u32;
        sorted_hashes.push(hash);
        ids.insert(word.clone(), id);
        words_by_id.push(word);
    }
    if words_by_id.len() > u32::MAX as usize {
        return Err(KenlmError::InvalidBinaryHeader);
    }
    Ok(TrieWriteVocab {
        words_by_id,
        ids,
        sorted_hashes,
    })
}
