use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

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

/// The scores of an n-gram in 8 bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub(crate) prob: f32,
    /// Has the bits [`NO_BACKOFF`] if there is none.
    backoff: f32,
}

/// A NaN that parsing and arithmetic do not produce.
const NO_BACKOFF: u32 = 0x7fff_ffff;

impl Entry {
    pub(crate) fn new(prob: f32, backoff: Option<f32>) -> Self {
        Self {
            prob,
            backoff: backoff.unwrap_or(f32::from_bits(NO_BACKOFF)),
        }
    }

    pub(crate) fn backoff(self) -> Option<f32> {
        (self.backoff.to_bits() != NO_BACKOFF).then_some(self.backoff)
    }

    pub(crate) fn backoff_or_zero(self) -> f32 {
        self.backoff().unwrap_or(0.0)
    }
}
