use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::model::vocabulary::Vocabulary;

pub(crate) type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

pub(crate) type EntryIdMap = FastHashMap<Box<[u32]>, Entry>;

pub(crate) struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(0xcbf29ce484222325)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

/// An n-gram with its scores, as in a line of an ARPA file.
#[derive(Clone, Debug, PartialEq)]
pub struct NGramEntry {
    /// The words, oldest first.
    pub words: Vec<String>,
    /// Log10 probability of the last word after the others.
    pub log_prob: f32,
    /// Log10 backoff weight, if the n-gram has one.
    pub backoff: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub(crate) prob: f32,
    pub(crate) backoff: Option<f32>,
}

impl Entry {
    pub(crate) fn backoff_or_zero(self) -> f32 {
        self.backoff.unwrap_or(0.0)
    }
}

pub(crate) fn build_entry_ids_by_order(
    entries: &FastHashMap<Vec<String>, Entry>,
    vocab: &Vocabulary,
) -> Vec<EntryIdMap> {
    let order = entries.keys().map(Vec::len).max().unwrap_or(0);
    let mut entry_ids_by_order = empty_entry_id_maps(order);
    for (words, entry) in entries {
        let Some(ids) = words
            .iter()
            .map(|word| vocab.index(word))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if let Some(bucket) = entry_ids_by_order.get_mut(ids.len()) {
            bucket.insert(ids.into_boxed_slice(), *entry);
        }
    }
    entry_ids_by_order
}

pub(crate) fn empty_entry_id_maps(order: usize) -> Vec<EntryIdMap> {
    (0..=order).map(|_| EntryIdMap::default()).collect()
}
