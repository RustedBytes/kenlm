use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::{self, BufRead};

use rayon::prelude::*;

use crate::estimate::config::{CountOptions, SpecialSymbolHandling};
use crate::estimate::error::CountError;
use crate::estimate::tokenize::{for_each_sentence_token, is_special_symbol};

/// N-grams of all orders and how often they occur.
pub type CountMap = BTreeMap<Vec<String>, u64>;

type InternedCountMap = HashMap<Box<[u32]>, u64>;

#[derive(Clone, Copy)]
pub(crate) struct CountFilter<'a> {
    pub(crate) limit_vocab: Option<&'a BTreeSet<String>>,
}

impl CountFilter<'_> {
    pub(crate) fn accepts_tokens(self, ngram: &[&str]) -> bool {
        self.limit_vocab.is_none_or(|vocab| {
            ngram
                .iter()
                .all(|word| is_special_symbol(word) || vocab.contains(*word))
        })
    }
}

/// Counts all n-grams up to `order` in memory.
///
/// Every line is a sentence and gets `<s>` and `</s>` around it.
///
/// # Errors
///
/// Fails if reading fails.
///
/// ```
/// let counts = kenlm_build::count_ngrams("a b a\n".as_bytes(), 2)?;
/// assert_eq!(counts[&vec!["a".to_owned()]], 2);
/// assert_eq!(counts[&vec!["<s>".to_owned(), "a".to_owned()]], 1);
/// # Ok::<_, std::io::Error>(())
/// ```
pub fn count_ngrams<R: BufRead>(reader: R, order: usize) -> std::io::Result<CountMap> {
    count_ngrams_with_options(
        reader,
        order,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Allow,
        },
    )
    .map_err(|error| match error {
        CountError::Io(error) => error,
        CountError::SpecialSymbol { line, symbol } => io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corpus line {line} contains reserved special symbol {symbol}"),
        ),
        CountError::Interrupted => {
            io::Error::new(io::ErrorKind::Interrupted, "operation interrupted")
        }
    })
}

/// Like [`count_ngrams`] with options.
///
/// # Errors
///
/// Fails if reading fails or the corpus has rejected symbols.
pub fn count_ngrams_with_options<R: BufRead>(
    reader: R,
    order: usize,
    options: CountOptions,
) -> Result<CountMap, CountError> {
    if order == 0 {
        return Ok(CountMap::new());
    }

    log::info!("counting n-grams in memory: order={order}");
    let lines = reader
        .lines()
        .enumerate()
        .map(|(line_index, line)| line.map(|line| (line_index + 1, line)))
        .collect::<Result<Vec<_>, _>>()?;

    let counts = lines
        .par_iter()
        .try_fold(LocalCounts::default, |mut counts, (line_number, line)| {
            count_sentence_ngrams_interned(&mut counts, line, order, options, *line_number)?;
            Ok::<_, CountError>(counts)
        })
        .try_reduce(LocalCounts::default, |mut left, right| {
            left.merge_from(right);
            Ok::<_, CountError>(left)
        })?;
    let counts = counts.into_count_map();
    log::info!(
        "finished in-memory n-gram counting: order={} lines={} unique_ngrams={}",
        order,
        lines.len(),
        counts.len()
    );
    Ok(counts)
}

fn count_sentence_ngrams_interned(
    counts: &mut LocalCounts,
    line: &str,
    order: usize,
    options: CountOptions,
    line_number: usize,
) -> Result<(), CountError> {
    let mut tokens = Vec::<u32>::new();
    for_each_sentence_token(line, options, line_number, |token| {
        tokens.push(counts.interner.intern(token));
    })?;
    for start in 0..tokens.len() {
        let max_len = order.min(tokens.len() - start);
        for len in 1..=max_len {
            *counts
                .ngrams
                .entry(tokens[start..start + len].to_vec().into_boxed_slice())
                .or_insert(0) += 1;
        }
    }
    Ok(())
}

#[derive(Clone, Default)]
pub(crate) struct TokenInterner {
    ids: HashMap<String, u32>,
    pub(crate) words: Vec<String>,
}

impl TokenInterner {
    pub(crate) fn intern(&mut self, word: &str) -> u32 {
        if let Some(id) = self.ids.get(word) {
            return *id;
        }
        let id = u32::try_from(self.words.len()).unwrap_or(u32::MAX);
        self.words.push(word.to_owned());
        self.ids.insert(word.to_owned(), id);
        id
    }

    pub(crate) fn word(&self, id: u32) -> &str {
        &self.words[id as usize]
    }
}

#[derive(Default)]
struct LocalCounts {
    interner: TokenInterner,
    ngrams: InternedCountMap,
}

impl LocalCounts {
    fn merge_from(&mut self, source: Self) {
        for (ngram, count) in source.ngrams {
            let mapped = ngram
                .iter()
                .map(|id| self.interner.intern(source.interner.word(*id)))
                .collect::<Vec<_>>()
                .into_boxed_slice();
            *self.ngrams.entry(mapped).or_insert(0) += count;
        }
    }

    fn into_count_map(self) -> CountMap {
        self.ngrams
            .into_iter()
            .map(|(ngram, count)| {
                let words = ngram
                    .iter()
                    .map(|id| self.interner.word(*id).to_owned())
                    .collect::<Vec<_>>();
                (words, count)
            })
            .collect()
    }
}

/// Keeps the n-grams made only of words in `vocab` and special symbols.
pub fn limit_counts_to_vocab(counts: &CountMap, vocab: &BTreeSet<String>) -> CountMap {
    counts
        .iter()
        .filter(|&(ngram, _count)| {
            ngram
                .iter()
                .all(|word| is_special_symbol(word) || vocab.contains(word))
        })
        .map(|(ngram, count)| (ngram.clone(), *count))
        .collect()
}
