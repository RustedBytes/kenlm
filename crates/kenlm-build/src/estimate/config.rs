use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::estimate::discount::DiscountConfig;

/// What to do with `<s>`, `</s>` and `<unk>` in a corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialSymbolHandling {
    /// Fail with an error. This is the default.
    Reject,
    /// Ignore the symbols and keep the rest of the line.
    Skip,
    /// Count them like other words.
    Allow,
}

/// Options for counting n-grams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CountOptions {
    /// What to do with reserved words in the corpus.
    pub special_symbols: SpecialSymbolHandling,
}

impl Default for CountOptions {
    fn default() -> Self {
        Self {
            special_symbols: SpecialSymbolHandling::Reject,
        }
    }
}

/// Memory limits and temporary files for counting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalCountConfig {
    /// Path that the names of temporary files start with. The directory must
    /// exist.
    pub temp_prefix: PathBuf,
    /// Number of n-grams to collect before writing them to a temporary file.
    pub max_records_in_memory: usize,
    /// Number of groups of temporary files to merge at the same time.
    pub max_parallel_merges: usize,
    /// Memory for sorting during Kneser-Ney estimation, on top of the
    /// vocabulary. Derived from `max_records_in_memory` when unset.
    pub memory_bytes: Option<usize>,
}

impl ExternalCountConfig {
    /// Uses one parallel merge per thread and derives the memory for sorting from
    /// `max_records_in_memory`.
    pub fn new<P: Into<PathBuf>>(temp_prefix: P, max_records_in_memory: usize) -> Self {
        Self {
            temp_prefix: temp_prefix.into(),
            max_records_in_memory: max_records_in_memory.max(1),
            max_parallel_merges: rayon::current_num_threads().max(1),
            memory_bytes: None,
        }
    }

    /// Limits the memory for sorting during Kneser-Ney estimation.
    #[must_use]
    pub fn with_memory_bytes(mut self, memory_bytes: usize) -> Self {
        self.memory_bytes = Some(memory_bytes);
        self
    }

    pub(crate) fn memory_budget_bytes(&self, order: usize) -> usize {
        self.memory_bytes.unwrap_or_else(|| {
            let record_bytes = (order + 2) * size_of::<u32>() + 16;
            self.max_records_in_memory.saturating_mul(2 * record_bytes)
        })
    }

    /// Limits how many merges run at the same time.
    pub fn with_max_parallel_merges(mut self, max_parallel_merges: usize) -> Self {
        self.max_parallel_merges = max_parallel_merges.max(1);
        self
    }
}

/// How to estimate probabilities from counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smoothing {
    /// Relative frequencies without smoothing or backoff.
    Mle,
    /// Add a constant to every count.
    AddK {
        /// The constant, which must be positive.
        k: f64,
    },
    /// Modified Kneser-Ney smoothing with fixed discounts.
    ModifiedKneserNey {
        /// Discounts for all orders.
        discount: DiscountConfig,
    },
    /// Modified Kneser-Ney smoothing with discounts estimated from the corpus.
    ///
    /// This is what KenLM does. It fails for tiny corpora.
    ModifiedKneserNeyEstimated,
    /// Like [`ModifiedKneserNeyEstimated`](Self::ModifiedKneserNeyEstimated) with
    /// discounts for orders whose discounts cannot be estimated.
    ModifiedKneserNeyEstimatedWithFallback {
        /// Discounts to fall back to.
        fallback: DiscountConfig,
    },
}

/// Options for estimating a model from a corpus.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalEstimateConfig {
    /// Length of the longest n-grams.
    pub order: usize,
    /// Options for counting.
    pub count_options: CountOptions,
    /// Memory limits and temporary files.
    pub external_count: ExternalCountConfig,
    /// How to estimate probabilities.
    pub smoothing: Smoothing,
    /// Remove n-grams whose count is not above the threshold of their order.
    /// Create the thresholds with
    /// [`normalize_prune_thresholds`](crate::normalize_prune_thresholds).
    pub prune_thresholds: Option<Vec<u64>>,
    /// Keep only n-grams made of these words.
    pub limit_vocab: Option<BTreeSet<String>>,
    /// Spread the unigram backoff mass over all words instead of giving it to
    /// `<unk>`. Only Kneser-Ney smoothing uses this.
    pub interpolate_unigrams: bool,
    /// Assume at least this many words when computing the uniform probability.
    pub vocab_pad: u64,
}

impl ExternalEstimateConfig {
    /// Uses [`Smoothing::Mle`] without pruning. Set
    /// [`smoothing`](Self::smoothing) to get a model that generalizes.
    pub fn new(order: usize, external_count: ExternalCountConfig) -> Self {
        Self {
            order,
            count_options: CountOptions::default(),
            external_count,
            smoothing: Smoothing::Mle,
            prune_thresholds: None,
            limit_vocab: None,
            interpolate_unigrams: true,
            vocab_pad: 0,
        }
    }
}
