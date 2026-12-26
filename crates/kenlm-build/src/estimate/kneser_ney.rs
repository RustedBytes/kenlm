//! Modified Kneser-Ney estimation in bounded memory.
//!
//! Follows the C++ `lmplz` pipeline: count full-order n-grams, derive adjusted
//! counts for the lower orders, turn them into uninterpolated probabilities
//! and backoffs, then interpolate the orders. Each step streams through an
//! external sort; only the vocabulary has to fit into memory.
//!
//! "Reversed" keys hold the last word first, so sorting them groups n-grams by
//! suffix and every n-gram directly follows its own suffix.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;

use kenlm_core::NGramEntry;
use kenlm_core::format::murmur_hash64a;
use rayon::prelude::*;

use crate::estimate::config::{CountOptions, ExternalCountConfig};
use crate::estimate::count::CountMap;
use crate::estimate::discount::{CountsOfCounts, DiscountConfig, chen_goodman_discount};
use crate::estimate::error::{BuildError, CountError, EstimateError};
use crate::estimate::prune::normalize_prune_thresholds;
use crate::estimate::shutdown::shutdown_requested;
use crate::estimate::sort::{RecordLayout, SortedRecords, Sorter, get_u64, put_u64};
use crate::estimate::tokenize::{BOS, EOS, UNK, for_each_sentence_token};

const UNK_ID: u32 = 0;
const BOS_ID: u32 = 1;
const EOS_ID: u32 = 2;

const RECORDS_PER_SHUTDOWN_CHECK: u64 = 1 << 16;

#[derive(Clone, Debug)]
pub(crate) enum DiscountPolicy {
    /// One discount per order, starting with unigrams.
    Fixed(Vec<DiscountConfig>),
    Estimated {
        fallback: Option<DiscountConfig>,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct KneserNeyConfig<'a> {
    pub(crate) discounts: DiscountPolicy,
    pub(crate) prune_thresholds: &'a [u64],
    pub(crate) limit_vocab: Option<&'a BTreeSet<String>>,
    pub(crate) interpolate_unigrams: bool,
    pub(crate) vocab_pad: u64,
}

struct Vocabulary {
    ids: HashMap<Box<str>, u32, BuildHasherDefault<WordHasher>>,
}

/// The hash function of KenLM, which is fast for short words.
#[derive(Default)]
struct WordHasher(u64);

impl Hasher for WordHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0 = murmur_hash64a(bytes, self.0);
    }

    /// Strings end with a constant byte, which does not matter for whole words.
    fn write_u8(&mut self, _: u8) {}

    fn finish(&self) -> u64 {
        self.0
    }
}

impl Vocabulary {
    fn new() -> Self {
        let mut vocabulary = Self {
            ids: HashMap::default(),
        };
        for word in [UNK, BOS, EOS] {
            vocabulary
                .ids
                .insert(word.into(), vocabulary.ids.len() as u32);
        }
        vocabulary
    }

    fn insert(&mut self, word: &str) -> io::Result<u32> {
        if let Some(id) = self.ids.get(word) {
            return Ok(*id);
        }
        let id = u32::try_from(self.ids.len())
            .map_err(|_| io::Error::other("vocabulary exceeds 2^32 words"))?;
        self.ids.insert(word.into(), id);
        Ok(id)
    }
}

/// Counts of the longest n-grams. Sentence starts are padded with `<s>`.
pub(crate) struct FullCounts {
    vocabulary: Vocabulary,
    order: usize,
    sorter: Sorter,
    record: Vec<u32>,
    is_empty: bool,
    temp_prefix: PathBuf,
    stage_budget: usize,
}

impl FullCounts {
    fn new(order: usize, external: &ExternalCountConfig) -> Self {
        let budget = external.memory_budget_bytes(order);
        Self {
            vocabulary: Vocabulary::new(),
            order,
            sorter: Sorter::new(
                RecordLayout {
                    key: order,
                    payload: 2,
                    sum_counts: true,
                },
                &external.temp_prefix,
                budget / 2,
            ),
            record: vec![0; order + 2],
            is_empty: true,
            temp_prefix: external.temp_prefix.clone(),
            // At most three sorters per order are alive at the same time.
            stage_budget: budget / 2 / (3 * order),
        }
    }

    /// Adds the longest n-gram that ends at the last of `words`.
    fn add(&mut self, words: &[u32], count: u64) -> io::Result<()> {
        let mut reversed = words.iter().rev();
        for slot in &mut self.record[..self.order] {
            *slot = reversed.next().copied().unwrap_or(BOS_ID);
        }
        put_u64(&mut self.record[self.order..], count);
        self.is_empty = false;
        self.sorter.push(&self.record)
    }

    pub(crate) fn from_corpus<R: BufRead>(
        mut reader: R,
        order: usize,
        options: CountOptions,
        external: &ExternalCountConfig,
    ) -> Result<Self, EstimateError> {
        let mut counts = Self::new(order, external);
        let mut line = String::new();
        let mut ids = Vec::new();
        let mut line_number = 0;
        loop {
            line.clear();
            if reader.read_line(&mut line).map_err(CountError::Io)? == 0 {
                break;
            }
            check_shutdown()?;
            line_number += 1;
            ids.clear();
            let mut insert_error = None;
            for_each_sentence_token(&line, options, line_number, |token| {
                match counts.vocabulary.insert(token) {
                    Ok(id) => ids.push(id),
                    Err(error) => insert_error = Some(error),
                }
            })?;
            if let Some(error) = insert_error {
                return Err(CountError::Io(error).into());
            }
            for end in 2..=ids.len() {
                if ids[end - 1] != BOS_ID {
                    counts
                        .add(&ids[end.saturating_sub(order)..end], 1)
                        .map_err(CountError::Io)?;
                }
            }
        }
        log::info!(
            "counted corpus: order={order} lines={line_number} vocabulary={}",
            counts.vocabulary.ids.len()
        );
        Ok(counts)
    }

    /// Rebuilds full-order counts from counts of all orders: shorter n-grams
    /// carry extra information only where they start a sentence.
    pub(crate) fn from_count_map(
        map: &CountMap,
        order: usize,
        external: &ExternalCountConfig,
    ) -> io::Result<Self> {
        let mut counts = Self::new(order, external);
        let mut ids = Vec::new();
        for (ngram, count) in map {
            let starts_sentence = ngram.len() > 1 && ngram[0] == BOS;
            let ends_with_bos = ngram.last().is_none_or(|word| word == BOS);
            if (ngram.len() != order && !starts_sentence) || ends_with_bos {
                continue;
            }
            ids.clear();
            for word in ngram {
                ids.push(counts.vocabulary.insert(word)?);
            }
            counts.add(&ids, *count)?;
        }
        Ok(counts)
    }

    fn stage_sorter(&self, key: usize, payload: usize) -> Sorter {
        Sorter::new(
            RecordLayout {
                key,
                payload,
                sum_counts: false,
            },
            &self.temp_prefix,
            self.stage_budget,
        )
    }

    pub(crate) fn estimate(
        mut self,
        config: &KneserNeyConfig<'_>,
    ) -> Result<Estimates, EstimateError> {
        if self.is_empty {
            return Err(BuildError::EmptyCounts.into());
        }
        let order = self.order;
        let words = std::mem::replace(&mut self.vocabulary, Vocabulary::new());
        let (words, ranks) = rank_words(words);
        let pruner = Pruner {
            thresholds: normalize_prune_thresholds(order, config.prune_thresholds)?,
            words: config.limit_vocab.map(|vocab| {
                let mut pruned = vec![false; words.len()];
                for (id, rank) in ranks.iter().enumerate().skip(EOS_ID as usize + 1) {
                    pruned[id] = !vocab.contains(&*words[*rank as usize]);
                }
                pruned
            }),
        };

        let layout_sorters = |payload| {
            (1..=order)
                .map(|length| self.stage_sorter(length, payload))
                .collect::<Vec<_>>()
        };
        let mut adjuster = Adjuster {
            pruner,
            sorters: layout_sorters(ADJUSTED_PAYLOAD),
            statistics: vec![OrderStatistics::default(); order],
            open: Vec::with_capacity(order),
            key: vec![0; order],
        };
        let output_sorters = layout_sorters(OUTPUT_PAYLOAD);
        let probability_sorters = layout_sorters(PROBABILITY_PAYLOAD);
        let gamma_sorters = (1..order)
            .map(|length| self.stage_sorter(length, GAMMA_PAYLOAD))
            .collect::<Vec<_>>();

        let mut full = self.sorter.finish().map_err(CountError::Io)?;
        adjuster.run(&mut full)?;
        drop(full);

        let statistics = &adjuster.statistics;
        let discounts = discounts(&config.discounts, statistics)?;
        for (index, (stats, discount)) in statistics.iter().zip(&discounts).enumerate() {
            log::info!(
                "order {}: ngrams={} kept={} discounts={discount:?}",
                index + 1,
                stats.total,
                stats.kept
            );
        }

        let mut gamma_sorters = gamma_sorters.into_iter();
        let stages = adjuster
            .sorters
            .into_iter()
            .zip(probability_sorters)
            .zip(discounts)
            .enumerate()
            .map(|(index, ((adjusted, output), discount))| {
                let stage = Uninterpolated {
                    length: index + 1,
                    discount,
                    interpolate_unigrams: config.interpolate_unigrams,
                    output,
                    gammas: if index == 0 {
                        None
                    } else {
                        gamma_sorters.next()
                    },
                };
                (stage, adjusted)
            })
            .collect::<Vec<_>>();
        let (probabilities, gammas): (Vec<_>, Vec<_>) = stages
            .into_par_iter()
            .map(|(stage, adjusted)| stage.run(adjusted.finish()?))
            .collect::<io::Result<Vec<_>>>()
            .map_err(CountError::Io)?
            .into_iter()
            .unzip();
        let gammas = gammas.into_iter().flatten().collect();

        // The uniform distribution covers <unk> but not <s>.
        let vocabulary_size = (adjuster.statistics[0].kept - 1)
            .max(config.vocab_pad)
            .max(1);
        let outputs = interpolate(
            probabilities,
            gammas,
            1.0 / vocabulary_size as f64,
            &ranks,
            output_sorters,
        )?;
        Ok(Estimates {
            words,
            counts: adjuster.statistics.iter().map(|stats| stats.kept).collect(),
            outputs,
        })
    }
}

fn check_shutdown() -> Result<(), CountError> {
    if shutdown_requested() {
        Err(CountError::Interrupted)
    } else {
        Ok(())
    }
}

/// Returns the words in lexicographic order and the position of every word id.
fn rank_words(vocabulary: Vocabulary) -> (Vec<Box<str>>, Vec<u32>) {
    let mut words = vocabulary.ids.into_iter().collect::<Vec<_>>();
    words.sort_unstable();
    let mut ranks = vec![0; words.len()];
    for (rank, (_, id)) in words.iter().enumerate() {
        ranks[*id as usize] = rank as u32;
    }
    (words.into_iter().map(|(word, _)| word).collect(), ranks)
}

fn discounts(
    policy: &DiscountPolicy,
    statistics: &[OrderStatistics],
) -> Result<Vec<DiscountConfig>, BuildError> {
    match policy {
        DiscountPolicy::Fixed(discounts) if discounts.len() >= statistics.len() => {
            Ok(discounts.clone())
        }
        DiscountPolicy::Fixed(discounts) => Err(BuildError::DiscountEstimationUnavailable {
            order: discounts.len() + 1,
        }),
        DiscountPolicy::Estimated { fallback } => statistics
            .iter()
            .enumerate()
            .map(|(index, stats)| {
                match (
                    chen_goodman_discount(stats.counts_of_counts, index + 1),
                    fallback,
                ) {
                    (Err(_), Some(fallback)) => {
                        log::warn!(
                            "cannot estimate discounts for order {}; using fallback {fallback:?}",
                            index + 1
                        );
                        Ok(*fallback)
                    }
                    (result, _) => result,
                }
            })
            .collect(),
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct OrderStatistics {
    counts_of_counts: CountsOfCounts,
    total: u64,
    kept: u64,
}

struct Pruner {
    thresholds: Vec<u64>,
    /// Word ids outside the vocabulary limit.
    words: Option<Vec<bool>>,
}

impl Pruner {
    fn is_pruned(&self, reversed: &[u32], actual_count: u64) -> bool {
        if reversed.len() == 1 && reversed[0] <= EOS_ID {
            return false;
        }
        actual_count <= self.thresholds[reversed.len() - 1]
            || self
                .words
                .as_ref()
                .is_some_and(|pruned| reversed.iter().any(|id| pruned[*id as usize]))
    }
}

#[derive(Clone, Copy)]
struct OpenNGram {
    adjusted: u64,
    actual: u64,
}

/// Key: context reversed, then the last word. Payload: adjusted count, pruned.
const ADJUSTED_PAYLOAD: usize = 3;

/// Derives Kneser-Ney adjusted counts for all orders from the full counts.
struct Adjuster {
    pruner: Pruner,
    sorters: Vec<Sorter>,
    statistics: Vec<OrderStatistics>,
    /// N-grams of length 1, 2, ... that are suffixes of the current record.
    open: Vec<OpenNGram>,
    key: Vec<u32>,
}

impl Adjuster {
    fn run(&mut self, full: &mut SortedRecords) -> Result<(), EstimateError> {
        let mut seen = 0_u64;
        // <unk> and <s> belong to every model, with a count of zero.
        self.emit(&[BOS_ID], 0, u64::MAX).map_err(CountError::Io)?;
        if full.peek().is_none_or(|record| record[0] != UNK_ID) {
            self.emit(&[UNK_ID], 0, u64::MAX).map_err(CountError::Io)?;
        }
        while let Some(record) = full.next().map_err(CountError::Io)? {
            seen += 1;
            if seen.is_multiple_of(RECORDS_PER_SHUTDOWN_CHECK) {
                check_shutdown()?;
            }
            self.add(record).map_err(CountError::Io)?;
        }
        self.close(0).map_err(CountError::Io)?;
        Ok(())
    }

    fn add(&mut self, record: &[u32]) -> io::Result<()> {
        let order = self.key.len();
        let (reversed, count) = record.split_at(order);
        let count = get_u64(count);
        // Everything before the sentence start is padding.
        let length = reversed
            .iter()
            .position(|id| *id == BOS_ID)
            .map_or(order, |position| position + 1);
        let shared = self
            .open
            .iter()
            .zip(&self.key)
            .zip(&reversed[..length])
            .take_while(|((_, open), new)| open == new)
            .count();
        self.close(shared)?;
        for open in &mut self.open {
            open.actual += count;
        }
        if shared == length {
            // Only text with explicit <s> tokens repeats a sentence start.
            self.open[length - 1].adjusted += count;
            return Ok(());
        }
        if let Some(extended) = self.open.last_mut() {
            extended.adjusted += 1;
        }
        self.key[..length].copy_from_slice(&reversed[..length]);
        for position in shared + 1..=length {
            self.open.push(OpenNGram {
                // Nothing can extend the longest n-grams or sentence starts to
                // the left, so they keep their real count.
                adjusted: if position == length { count } else { 1 },
                actual: count,
            });
        }
        Ok(())
    }

    fn close(&mut self, keep: usize) -> io::Result<()> {
        while self.open.len() > keep {
            let length = self.open.len();
            if let Some(ngram) = self.open.pop() {
                let key = std::mem::take(&mut self.key);
                let result = self.emit(&key[..length], ngram.adjusted, ngram.actual);
                self.key = key;
                result?;
            }
        }
        Ok(())
    }

    fn emit(&mut self, reversed: &[u32], adjusted: u64, actual: u64) -> io::Result<()> {
        let length = reversed.len();
        let pruned = self.pruner.is_pruned(reversed, actual);
        let statistics = &mut self.statistics[length - 1];
        statistics.total += 1;
        statistics.kept += u64::from(!pruned);
        statistics.counts_of_counts.add(adjusted);

        let mut record = [0_u32; MAX_STACK_RECORD];
        let mut heap_record;
        let record = if length + ADJUSTED_PAYLOAD <= MAX_STACK_RECORD {
            &mut record[..length + ADJUSTED_PAYLOAD]
        } else {
            heap_record = vec![0; length + ADJUSTED_PAYLOAD];
            &mut heap_record
        };
        record[..length - 1].copy_from_slice(&reversed[1..]);
        record[length - 1] = reversed[0];
        put_u64(&mut record[length..], adjusted);
        record[length + 2] = u32::from(pruned);
        self.sorters[length - 1].push(record)
    }
}

const MAX_STACK_RECORD: usize = 16;

/// Key: reversed n-gram. Payload: uninterpolated probability, context backoff.
const PROBABILITY_PAYLOAD: usize = 4;
/// Key: reversed context. Payload: log10 of its backoff.
const GAMMA_PAYLOAD: usize = 1;

struct Follower {
    word: u32,
    adjusted: u64,
    pruned: bool,
}

/// Computes uninterpolated probabilities and context backoffs for one order.
struct Uninterpolated {
    length: usize,
    discount: DiscountConfig,
    interpolate_unigrams: bool,
    output: Sorter,
    /// Unigrams have no context.
    gammas: Option<Sorter>,
}

impl Uninterpolated {
    /// Returns the probabilities and the backoffs.
    fn run(
        mut self,
        mut adjusted: SortedRecords,
    ) -> io::Result<(SortedRecords, Option<SortedRecords>)> {
        let context_length = self.length - 1;
        let mut context = vec![0; context_length];
        let mut output = vec![0; self.length + PROBABILITY_PAYLOAD];
        // A context has at most one follower per vocabulary word.
        let mut followers = Vec::<Follower>::new();
        while let Some(record) = adjusted.peek() {
            context.copy_from_slice(&record[..context_length]);
            followers.clear();
            while adjusted
                .peek()
                .is_some_and(|record| record[..context_length] == context)
                && let Some(record) = adjusted.next()?
            {
                followers.push(Follower {
                    word: record[context_length],
                    adjusted: get_u64(&record[self.length..]),
                    pruned: record[self.length + 2] != 0,
                });
            }
            let (denominator, gamma) = self.context_totals(&followers);
            if let Some(gammas) = &mut self.gammas {
                let record = &mut output[..context_length + GAMMA_PAYLOAD];
                record[..context_length].copy_from_slice(&context);
                record[context_length] = (gamma.log10() as f32).to_bits();
                gammas.push(record)?;
            }
            output[1..self.length].copy_from_slice(&context);
            self.write_followers(&mut output, &followers, denominator, gamma)?;
        }
        drop(adjusted);
        let gammas = self.gammas.map(Sorter::finish).transpose()?;
        Ok((self.output.finish()?, gammas))
    }

    fn context_totals(&self, followers: &[Follower]) -> (f64, f64) {
        let mut denominator = 0_u64;
        // Pruned n-grams give their whole mass to the backoff.
        let mut pruned_mass = 0_u64;
        let mut discounted = 0.0;
        for follower in followers {
            denominator += follower.adjusted;
            if follower.pruned {
                pruned_mass += follower.adjusted;
            } else {
                discounted += self.discount.for_count(follower.adjusted);
            }
        }
        let denominator = denominator.max(1) as f64;
        (denominator, (discounted + pruned_mass as f64) / denominator)
    }

    /// `record` has the context already.
    fn write_followers(
        &mut self,
        record: &mut [u32],
        followers: &[Follower],
        denominator: f64,
        gamma: f64,
    ) -> io::Result<()> {
        for follower in followers.iter().filter(|follower| !follower.pruned) {
            let count = follower.adjusted as f64;
            let mut probability =
                (count - self.discount.for_count(follower.adjusted)) / denominator;
            let mut weight = gamma;
            if self.length == 1 {
                if follower.word == BOS_ID {
                    // <s> is given, so scoring it explicitly costs nothing.
                    (probability, weight) = (1.0, 0.0);
                } else if !self.interpolate_unigrams {
                    if follower.word == UNK_ID {
                        probability += gamma;
                    }
                    weight = 0.0;
                }
            }
            record[0] = follower.word;
            put_u64(&mut record[self.length..], probability.to_bits());
            put_u64(&mut record[self.length + 2..], weight.to_bits());
            self.output.push(record)?;
        }
        Ok(())
    }
}

/// Key: lexicographic word ranks. Payload: log10 probability, log10 backoff.
const OUTPUT_PAYLOAD: usize = 2;

/// Interpolates all orders at once, visiting every n-gram after its suffix.
fn interpolate(
    probabilities: Vec<SortedRecords>,
    gammas: Vec<SortedRecords>,
    uniform: f64,
    ranks: &[u32],
    mut outputs: Vec<Sorter>,
) -> Result<Vec<SortedRecords>, EstimateError> {
    let order = probabilities.len();
    let mut interpolation = Interpolation {
        key: vec![0; order],
        suffix_probabilities: vec![uniform; order + 1],
        length: 1,
        probabilities,
        gammas,
    };
    let mut batch = vec![Vec::new(); order];
    let mut next_batch = vec![Vec::new(); order];
    interpolation.fill(&mut batch)?;
    while batch.iter().any(|records| !records.is_empty()) {
        // Only the interpolation itself depends on the order of n-grams.
        let (filled, written) = rayon::join(
            || interpolation.fill(&mut next_batch),
            || {
                batch.par_iter().zip(&mut outputs).enumerate().try_for_each(
                    |(index, (records, output))| {
                        write_interpolated(records, index + 1, ranks, output)
                    },
                )
            },
        );
        filled?;
        written.map_err(CountError::Io)?;
        std::mem::swap(&mut batch, &mut next_batch);
    }
    if interpolation
        .probabilities
        .iter()
        .any(|records| records.peek().is_some())
    {
        return Err(
            CountError::Io(io::Error::other("n-gram without its suffix in the model")).into(),
        );
    }
    drop(interpolation);
    Ok(outputs
        .into_par_iter()
        .map(Sorter::finish)
        .collect::<io::Result<_>>()
        .map_err(CountError::Io)?)
}

/// Key: reversed n-gram. Payload: probability, log10 backoff.
const INTERPOLATED_PAYLOAD: usize = 3;
/// N-grams that are interpolated before they are written.
const INTERPOLATED_BATCH: u64 = 1 << 16;

struct Interpolation {
    probabilities: Vec<SortedRecords>,
    gammas: Vec<SortedRecords>,
    key: Vec<u32>,
    /// The item `n` belongs to the current n-gram of length `n`.
    suffix_probabilities: Vec<f64>,
    /// The length of the next n-gram if it extends the current one.
    length: usize,
}

impl Interpolation {
    /// Replaces the records in `batch` with the next ones, by order. There are
    /// none at the end.
    fn fill(&mut self, batch: &mut [Vec<u32>]) -> Result<(), EstimateError> {
        check_shutdown()?;
        batch.iter_mut().for_each(Vec::clear);
        let mut count = 0;
        while count < INTERPOLATED_BATCH {
            let length = self.length;
            let suffix = length - 1;
            let follows = self.probabilities[suffix]
                .peek()
                .is_some_and(|record| record[..suffix] == self.key[..suffix]);
            if !follows {
                if length == 1 {
                    break;
                }
                self.length -= 1;
                continue;
            }
            let Some(record) = self.probabilities[suffix].next().map_err(CountError::Io)? else {
                break;
            };
            count += 1;
            self.key[..length].copy_from_slice(&record[..length]);
            let own = f64::from_bits(get_u64(&record[length..]));
            let weight = f64::from_bits(get_u64(&record[length + 2..]));
            let probability = own + weight * self.suffix_probabilities[suffix];
            self.suffix_probabilities[length] = probability;
            let key = &self.key[..length];
            let backoff = match self.gammas.get_mut(suffix) {
                Some(gammas) => context_backoff(gammas, key).map_err(CountError::Io)?,
                None => 0.0,
            };
            let records = &mut batch[suffix];
            records.extend_from_slice(key);
            let bits = probability.to_bits();
            records.extend([bits as u32, (bits >> 32) as u32, backoff.to_bits()]);
            self.length = (length + 1).min(self.key.len());
        }
        Ok(())
    }
}

/// Sorts interpolated n-grams of one order by their words.
fn write_interpolated(
    records: &[u32],
    length: usize,
    ranks: &[u32],
    output: &mut Sorter,
) -> io::Result<()> {
    let mut sorted = vec![0; length + OUTPUT_PAYLOAD];
    for record in records.chunks_exact(length + INTERPOLATED_PAYLOAD) {
        for (rank, id) in sorted.iter_mut().zip(record[..length].iter().rev()) {
            *rank = ranks[*id as usize];
        }
        let probability = f64::from_bits(get_u64(&record[length..]));
        // Rounding can push a probability slightly above one.
        sorted[length] = (probability.log10() as f32).min(0.0).to_bits();
        sorted[length + 1] = record[length + 2];
        output.push(&sorted)?;
    }
    Ok(())
}

/// Log10 of the backoff of `context`, or zero if nothing follows it in the corpus.
fn context_backoff(gammas: &mut SortedRecords, context: &[u32]) -> io::Result<f32> {
    while let Some(record) = gammas.peek() {
        match record[..context.len()].cmp(context) {
            Ordering::Less => {
                gammas.next()?;
            }
            Ordering::Equal => return Ok(f32::from_bits(record[context.len()])),
            Ordering::Greater => break,
        }
    }
    Ok(0.0)
}

/// Lines of the ARPA file that are formatted at once.
const ARPA_CHUNK: usize = 1 << 10;

fn arpa_lines(
    records: &[u32],
    length: usize,
    has_backoff: bool,
    words: &[Box<str>],
) -> io::Result<Vec<u8>> {
    let mut lines = Vec::with_capacity(ARPA_CHUNK * 64);
    for record in records.chunks_exact(length + OUTPUT_PAYLOAD) {
        write!(lines, "{}", f32::from_bits(record[length]))?;
        let mut separator = b'\t';
        for rank in &record[..length] {
            lines.push(separator);
            lines.extend_from_slice(words[*rank as usize].as_bytes());
            separator = b' ';
        }
        if has_backoff {
            write!(lines, "\t{}", f32::from_bits(record[length + 1]))?;
        }
        lines.push(b'\n');
    }
    Ok(lines)
}

/// Finished model, ready to be read once in ARPA order.
pub(crate) struct Estimates {
    /// Words in lexicographic order; output records refer to positions here.
    words: Vec<Box<str>>,
    counts: Vec<u64>,
    outputs: Vec<SortedRecords>,
}

impl Estimates {
    pub(crate) fn write_arpa<W: Write>(mut self, writer: &mut W) -> Result<(), EstimateError> {
        let mut writer = BufWriter::with_capacity(1 << 20, writer);
        self.write_to(&mut writer)
            .and_then(|()| writer.flush())
            .map_err(|error| CountError::Io(error).into())
    }

    fn write_to<W: Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writeln!(writer, "\\data\\")?;
        for (index, count) in self
            .counts
            .iter()
            .enumerate()
            .filter(|(_, count)| **count > 0)
        {
            writeln!(writer, "ngram {}={count}", index + 1)?;
        }
        writeln!(writer)?;
        let order = self.outputs.len();
        for (index, records) in self.outputs.iter_mut().enumerate() {
            let length = index + 1;
            if records.peek().is_none() {
                continue;
            }
            writeln!(writer, "\\{length}-grams:")?;
            let (mut batch, mut next_batch) = (Vec::new(), Vec::new());
            records.next_batch(&mut batch)?;
            while !batch.is_empty() {
                let words = &self.words;
                let (text, read) = rayon::join(
                    || {
                        batch
                            .par_chunks(ARPA_CHUNK * (length + OUTPUT_PAYLOAD))
                            .map(|records| arpa_lines(records, length, length < order, words))
                            .collect::<io::Result<Vec<_>>>()
                    },
                    || records.next_batch(&mut next_batch),
                );
                read?;
                for lines in text? {
                    writer.write_all(&lines)?;
                }
                std::mem::swap(&mut batch, &mut next_batch);
            }
            writeln!(writer)?;
        }
        writeln!(writer, "\\end\\")
    }

    pub(crate) fn into_entries(mut self) -> io::Result<Vec<NGramEntry>> {
        let order = self.outputs.len();
        let mut entries = Vec::new();
        for (index, records) in self.outputs.iter_mut().enumerate() {
            let length = index + 1;
            while let Some(record) = records.next()? {
                entries.push(NGramEntry {
                    words: record[..length]
                        .iter()
                        .map(|rank| self.words[*rank as usize].to_string())
                        .collect(),
                    log_prob: f32::from_bits(record[length]),
                    backoff: (length < order).then(|| f32::from_bits(record[length + 1])),
                });
            }
        }
        Ok(entries)
    }
}
