use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};

use kenlm_core::{Model, NGramEntry, Result, split_tokens, write_arpa_entries};

/// How to select n-grams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterMode {
    /// Keep everything.
    Copy,
    /// Keep n-grams made only of words in one vocabulary.
    Single,
    /// Create one output per sentence. [`filter_arpa`] treats this like
    /// [`Single`](Self::Single); see [`filter_arpa_phrase_multiple`].
    Multiple,
    /// Keep n-grams that at least one sentence needs. [`filter_arpa`] treats this
    /// like [`Single`](Self::Single); see [`filter_arpa_phrase_union`].
    Union,
}

/// Options of [`filter_arpa`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FilterConfig {
    /// How to select n-grams.
    pub mode: FilterMode,
    /// Check only the context, so that the last word may be any word.
    pub context_only: bool,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            mode: FilterMode::Single,
            context_only: false,
        }
    }
}

/// Reads a vocabulary: words separated by spaces or line breaks.
pub fn parse_vocab(input: &str) -> HashSet<String> {
    input
        .lines()
        .flat_map(split_tokens)
        .map(ToOwned::to_owned)
        .collect()
}

/// Phrases that a translation system may use, by sentence.
///
/// An n-gram matches a sentence if joining phrases of that sentence can produce
/// it.
#[derive(Clone, Debug, Default)]
pub struct PhraseVocab {
    sentence_count: usize,
    substrings: PhraseSubstrings,
}

impl PhraseVocab {
    /// Number of sentences.
    pub fn sentence_count(&self) -> usize {
        self.sentence_count
    }

    fn matching_sentences(&self, words: &[String]) -> Vec<usize> {
        let words = phrase_words(words);
        if words.is_empty() {
            return (0..self.sentence_count).collect();
        }
        self.substrings.matching_sentences(words)
    }
}

#[derive(Clone, Debug, Default)]
struct PhraseSubstrings {
    table: HashMap<Box<[String]>, PhraseRelation>,
}

#[derive(Clone, Debug, Default)]
struct PhraseRelation {
    substring: Vec<usize>,
    left: Vec<usize>,
    right: Vec<usize>,
    phrase: Vec<usize>,
}

/// Reads phrases: one sentence per line, phrases separated by tabs, and words
/// separated by spaces. Empty lines are skipped.
pub fn parse_phrase_vocab(input: &str) -> PhraseVocab {
    let mut substrings = PhraseSubstrings::default();
    let mut sentence_count = 0usize;
    for line in input.lines() {
        let mut sentence_content = false;
        for phrase in line.split(['\t', '\x0b']) {
            let words = split_tokens(phrase)
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            if words.is_empty() {
                continue;
            }
            sentence_content = true;
            substrings.add_phrase(sentence_count, &words);
        }
        if sentence_content {
            sentence_count += 1;
        }
    }
    let phrases = PhraseVocab {
        sentence_count,
        substrings,
    };
    log::info!(
        "parsed phrase vocabulary: sentences={} phrase_segments={}",
        phrases.sentence_count,
        phrases.substrings.table.len()
    );
    phrases
}

/// Writes the n-grams made only of words in `vocab` as an ARPA model.
///
/// The special words `<s>`, `</s>` and `<unk>` always stay. Scores are not
/// changed.
///
/// # Errors
///
/// Fails if writing fails or the model cannot list its n-grams, like KenLM
/// hash tables.
pub fn filter_arpa<W: Write>(
    model: &Model,
    vocab: &HashSet<String>,
    config: FilterConfig,
    writer: &mut W,
) -> Result<()> {
    if config.mode == FilterMode::Copy {
        return model.write_arpa(writer);
    }

    let entries = model.ngrams()?;
    let kept = entries
        .iter()
        .filter(|entry| keep_entry(entry, vocab, config.context_only))
        .cloned()
        .collect::<Vec<_>>();
    log::info!(
        "filtered ARPA entries: mode={:?} context_only={} input={} kept={} vocab={}",
        config.mode,
        config.context_only,
        entries.len(),
        kept.len(),
        vocab.len()
    );
    write_arpa_entries(model.order(), kept.iter(), writer)
}

/// Like [`filter_arpa`] for a vocabulary that [`parse_vocab`] reads.
///
/// # Errors
///
/// See [`filter_arpa`].
pub fn filter_arpa_for_vocab_text<W: Write>(
    model: &Model,
    vocab_text: &str,
    config: FilterConfig,
    writer: &mut W,
) -> Result<()> {
    filter_arpa(model, &parse_vocab(vocab_text), config, writer)
}

/// Writes the n-grams that match at least one sentence as an ARPA model.
///
/// With `context_only` the last word of each n-gram may be any word.
///
/// # Errors
///
/// Fails if writing fails or the model cannot list its n-grams.
pub fn filter_arpa_phrase_union<W: Write>(
    model: &Model,
    phrases: &PhraseVocab,
    context_only: bool,
    writer: &mut W,
) -> Result<()> {
    let entries = model.ngrams()?;
    let kept = entries
        .iter()
        .filter(|entry| {
            !phrases
                .matching_sentences(entry_filter_words(entry, context_only))
                .is_empty()
        })
        .cloned()
        .collect::<Vec<_>>();
    log::info!(
        "filtered ARPA phrase union: input={} kept={} phrase_sentences={} context_only={}",
        entries.len(),
        kept.len(),
        phrases.sentence_count(),
        context_only
    );
    write_arpa_entries(model.order(), kept.iter(), writer)
}

/// Returns the n-grams that match each sentence.
///
/// With `context_only` the last word of each n-gram may be any word.
///
/// # Errors
///
/// Fails if the model cannot list its n-grams.
pub fn filter_arpa_phrase_multiple(
    model: &Model,
    phrases: &PhraseVocab,
    context_only: bool,
) -> Result<Vec<Vec<NGramEntry>>> {
    let mut outputs = vec![Vec::<NGramEntry>::new(); phrases.sentence_count()];
    for entry in model.ngrams()? {
        for sentence in phrases.matching_sentences(entry_filter_words(&entry, context_only)) {
            if let Some(output) = outputs.get_mut(sentence) {
                output.push(entry.clone());
            }
        }
    }
    log::info!(
        "filtered ARPA phrase multiple: outputs={} total_kept={} context_only={}",
        outputs.len(),
        outputs.iter().map(Vec::len).sum::<usize>(),
        context_only
    );
    Ok(outputs)
}

/// Copies the lines whose n-gram is made only of words in `vocab`.
///
/// The n-gram ends at the first tab. With `context_only` the last word may be any word.
///
/// # Errors
///
/// Fails if reading or writing fails.
pub fn filter_raw<R: BufRead, W: Write>(
    reader: R,
    vocab: &HashSet<String>,
    context_only: bool,
    writer: &mut W,
) -> std::io::Result<()> {
    let mut input_lines = 0usize;
    let mut kept_lines = 0usize;
    for line in reader.lines() {
        let line = line?;
        input_lines += 1;
        let token_part = line
            .split_once('\t')
            .map_or(line.as_str(), |(tokens, _)| tokens);
        if raw_words_allowed(token_part, vocab, context_only) {
            writeln!(writer, "{line}")?;
            kept_lines += 1;
        }
    }
    log::info!(
        "filtered raw entries: input={} kept={} vocab={} context_only={}",
        input_lines,
        kept_lines,
        vocab.len(),
        context_only
    );
    Ok(())
}

/// Copies the lines whose n-gram matches at least one sentence.
///
/// With `context_only` the last word of each n-gram may be any word.
///
/// # Errors
///
/// Fails if reading or writing fails.
pub fn filter_raw_phrase_union<R: BufRead, W: Write>(
    reader: R,
    phrases: &PhraseVocab,
    context_only: bool,
    writer: &mut W,
) -> std::io::Result<()> {
    let mut input_lines = 0usize;
    let mut kept_lines = 0usize;
    for line in reader.lines() {
        let line = line?;
        input_lines += 1;
        let words = raw_filter_words(&line, context_only);
        if !phrases.matching_sentences(&words).is_empty() {
            writeln!(writer, "{line}")?;
            kept_lines += 1;
        }
    }
    log::info!(
        "filtered raw phrase union: input={} kept={} phrase_sentences={} context_only={}",
        input_lines,
        kept_lines,
        phrases.sentence_count(),
        context_only
    );
    Ok(())
}

/// Copies the lines whose n-gram matches a sentence to the writer of that
/// sentence.
///
/// With `context_only` the last word of each n-gram may be any word.
///
/// # Errors
///
/// Fails if reading or writing fails.
pub fn filter_raw_phrase_multiple<R: BufRead, W: Write>(
    reader: R,
    phrases: &PhraseVocab,
    context_only: bool,
    writers: &mut [W],
) -> std::io::Result<()> {
    let mut input_lines = 0usize;
    let mut writes = 0usize;
    for line in reader.lines() {
        let line = line?;
        input_lines += 1;
        let words = raw_filter_words(&line, context_only);
        for sentence in phrases.matching_sentences(&words) {
            if let Some(writer) = writers.get_mut(sentence) {
                writeln!(writer, "{line}")?;
                writes += 1;
            }
        }
    }
    log::info!(
        "filtered raw phrase multiple: input={} writes={} outputs={} context_only={}",
        input_lines,
        writes,
        writers.len(),
        context_only
    );
    Ok(())
}

/// Writes the target words that a phrase table offers for each source sentence.
///
/// The phrase table has lines like `source phrase ||| target phrase ||| ...`.
/// Every source sentence yields one line with sorted words.
///
/// # Errors
///
/// Fails if reading or writing fails.
pub fn phrase_table_vocab<R: BufRead, W: Write>(
    source_sentences: &str,
    phrase_table: R,
    writer: &mut W,
) -> std::io::Result<()> {
    let sources = source_sentences
        .lines()
        .map(|line| split_tokens(line).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut per_sentence = vec![HashSet::<String>::new(); sources.len()];

    let mut phrase_rows = 0usize;
    for line in phrase_table.lines() {
        let line = line?;
        phrase_rows += 1;
        let mut parts = line.split("|||").map(str::trim);
        let Some(source_phrase) = parts.next() else {
            continue;
        };
        let Some(target_phrase) = parts.next() else {
            continue;
        };
        let source_words = split_tokens(source_phrase).collect::<Vec<_>>();
        if source_words.is_empty() {
            continue;
        }
        let target_words = split_tokens(target_phrase)
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        for (idx, sentence) in sources.iter().enumerate() {
            if contains_phrase(sentence, &source_words) {
                per_sentence[idx].extend(target_words.iter().cloned());
            }
        }
    }

    for words in per_sentence {
        let mut words = words.into_iter().collect::<Vec<_>>();
        words.sort();
        writeln!(writer, "{}", words.join(" "))?;
    }
    log::info!(
        "extracted phrase-table vocabulary: source_sentences={} phrase_rows={}",
        sources.len(),
        phrase_rows
    );
    Ok(())
}

impl PhraseSubstrings {
    fn add_phrase(&mut self, sentence_id: usize, words: &[String]) {
        for start in 0..words.len() {
            for finish in start + 1..=words.len() {
                let relation = self
                    .table
                    .entry(words[start..finish].to_vec().into_boxed_slice())
                    .or_default();
                append_sentence(&mut relation.substring, sentence_id);
                if start == 0 {
                    append_sentence(&mut relation.left, sentence_id);
                }
                if finish == words.len() {
                    append_sentence(&mut relation.right, sentence_id);
                    if start == 0 {
                        append_sentence(&mut relation.phrase, sentence_id);
                    }
                }
            }
        }
    }

    fn matching_sentences(&self, words: &[String]) -> Vec<usize> {
        let Some(last) = words.len().checked_sub(1) else {
            return Vec::new();
        };
        let mut reachable = vec![Vec::<usize>::new(); words.len()];

        for to in 0..words.len() {
            let segment = &words[..=to];
            let sentences = if to == last {
                self.table.get(segment).map(|relation| &relation.substring)
            } else {
                self.table.get(segment).map(|relation| &relation.right)
            };
            if let Some(sentences) = sentences {
                union_sorted(&mut reachable[to], sentences);
            }
        }

        for from in 1..words.len() {
            if reachable[from - 1].is_empty() {
                continue;
            }
            for to in from..words.len() {
                let segment = &words[from..=to];
                let sentences = if to == last {
                    self.table.get(segment).map(|relation| &relation.left)
                } else {
                    self.table.get(segment).map(|relation| &relation.phrase)
                };
                let Some(sentences) = sentences else {
                    continue;
                };
                let (before, current_and_after) = reachable.split_at_mut(to);
                union_sorted_from_intersection(
                    &mut current_and_after[0],
                    &before[from - 1],
                    sentences,
                );
            }
        }

        reachable.pop().unwrap_or_default()
    }
}

fn append_sentence(sentences: &mut Vec<usize>, sentence_id: usize) {
    if sentences.last().copied() != Some(sentence_id) {
        sentences.push(sentence_id);
    }
}

fn union_sorted(into: &mut Vec<usize>, other: &[usize]) {
    if other.is_empty() {
        return;
    }
    if into.is_empty() {
        into.extend_from_slice(other);
        return;
    }
    let mut merged = Vec::with_capacity(into.len() + other.len());
    let mut left = 0usize;
    let mut right = 0usize;
    while left < into.len() || right < other.len() {
        let next = match (into.get(left), other.get(right)) {
            (Some(left_value), Some(right_value)) if left_value <= right_value => {
                left += 1;
                *left_value
            }
            (Some(_), Some(right_value)) => {
                right += 1;
                *right_value
            }
            (Some(left_value), None) => {
                left += 1;
                *left_value
            }
            (None, Some(right_value)) => {
                right += 1;
                *right_value
            }
            (None, None) => break,
        };
        if merged.last().copied() != Some(next) {
            merged.push(next);
        }
    }
    *into = merged;
}

fn union_sorted_from_intersection(into: &mut Vec<usize>, left: &[usize], right: &[usize]) {
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;
    while left_idx < left.len() && right_idx < right.len() {
        match left[left_idx].cmp(&right[right_idx]) {
            std::cmp::Ordering::Less => left_idx += 1,
            std::cmp::Ordering::Greater => right_idx += 1,
            std::cmp::Ordering::Equal => {
                append_sorted_unique(into, left[left_idx]);
                left_idx += 1;
                right_idx += 1;
            }
        }
    }
}

fn append_sorted_unique(values: &mut Vec<usize>, value: usize) {
    match values.binary_search(&value) {
        Ok(_) => {}
        Err(index) => values.insert(index, value),
    }
}

fn keep_entry(entry: &NGramEntry, vocab: &HashSet<String>, context_only: bool) -> bool {
    let words = entry_filter_words(entry, context_only);
    words
        .iter()
        .all(|word| is_special(word) || vocab.contains(word))
}

fn raw_words_allowed(token_part: &str, vocab: &HashSet<String>, context_only: bool) -> bool {
    let mut previous = None;
    let mut saw_multiple = false;
    for word in split_tokens(token_part) {
        if let Some(previous) = previous.replace(word) {
            saw_multiple = true;
            if !is_special(previous) && !vocab.contains(previous) {
                return false;
            }
        }
    }
    if context_only && saw_multiple {
        return true;
    }
    if let Some(word) = previous
        && !is_special(word)
        && !vocab.contains(word)
    {
        return false;
    }
    true
}

fn entry_filter_words(entry: &NGramEntry, context_only: bool) -> &[String] {
    if context_only && entry.words.len() > 1 {
        &entry.words[..entry.words.len() - 1]
    } else {
        &entry.words[..]
    }
}

fn raw_filter_words(line: &str, context_only: bool) -> Vec<String> {
    let token_part = line.split_once('\t').map_or(line, |(tokens, _)| tokens);
    let mut words = split_tokens(token_part)
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    if context_only && words.len() > 1 {
        words.pop();
    }
    words
}

fn phrase_words(words: &[String]) -> &[String] {
    let mut start = 0usize;
    if words
        .first()
        .is_some_and(|word| word.len() >= 2 && word.starts_with('<') && word.ends_with('>'))
    {
        start = 1;
    }
    let end = words[start..]
        .iter()
        .position(|word| word.as_str() == "</s>")
        .map_or(words.len(), |position| start + position);
    &words[start..end]
}

fn is_special(word: &str) -> bool {
    matches!(word, "<s>" | "</s>" | "<unk>")
}

fn contains_phrase(sentence: &[&str], phrase: &[&str]) -> bool {
    phrase.len() <= sentence.len()
        && sentence
            .windows(phrase.len())
            .any(|window| window == phrase)
}

#[cfg(test)]
mod tests;
