//! All n-grams of a model as word ids, one table per order.

use crate::model::entry::{Entry, FastHashMap};
use crate::model::vocabulary::UNK;

/// Marks a free bucket. Tables are limited to fewer rows than that.
const FREE: u32 = u32::MAX;

/// The n-grams of a model that did not come from a KenLM binary file.
#[derive(Clone, Debug, Default)]
pub(crate) struct NGramTables {
    /// Words by id. `<unk>` always has the id 0, even if the model lacks it.
    words: Vec<String>,
    /// Ids from here on belong to words that are missing from the vocabulary
    /// because they have no unigram.
    known_words: u32,
    /// Tables by order, starting with unigrams.
    orders: Vec<NGramTable>,
}

impl NGramTables {
    /// The words of the vocabulary by id, with `<unk>` first in any case.
    pub(crate) fn vocabulary_words(&self) -> &[String] {
        &self.words[..self.known_words as usize]
    }

    pub(crate) fn words_of<'a>(&'a self, ids: &'a [u32]) -> impl Iterator<Item = &'a String> {
        ids.iter().map(|id| &self.words[*id as usize])
    }

    pub(crate) fn len(&self) -> usize {
        self.orders.iter().map(|table| table.entries.len()).sum()
    }

    pub(crate) fn get(&self, ids: &[u32]) -> Option<Entry> {
        let table = self.orders.get(ids.len().checked_sub(1)?)?;
        table.find(ids).map(|row| table.entries[row])
    }

    /// All n-grams, by order and then as in the file.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&[u32], Entry)> {
        self.orders.iter().flat_map(NGramTable::iter)
    }

    /// The n-grams of one order whose words are all in the vocabulary.
    pub(crate) fn known(&self, order: usize) -> impl Iterator<Item = (&[u32], Entry)> {
        self.orders
            .get(order - 1)
            .into_iter()
            .flat_map(NGramTable::iter)
            .filter(|(ids, _)| ids.iter().all(|id| *id < self.known_words))
    }
}

/// The n-grams of one order.
#[derive(Clone, Debug)]
struct NGramTable {
    order: usize,
    /// `order` ids per row.
    ids: Vec<u32>,
    entries: Vec<Entry>,
    /// Hash table of rows with linear probing.
    buckets: Vec<u32>,
}

impl NGramTable {
    fn new(order: usize) -> Self {
        Self {
            order,
            ids: Vec::new(),
            entries: Vec::new(),
            buckets: Vec::new(),
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&[u32], Entry)> {
        self.ids
            .chunks_exact(self.order)
            .zip(self.entries.iter().copied())
    }

    fn row(&self, row: usize) -> &[u32] {
        &self.ids[row * self.order..(row + 1) * self.order]
    }

    fn find(&self, ids: &[u32]) -> Option<usize> {
        if self.buckets.is_empty() {
            return None;
        }
        self.probe(ids).ok()
    }

    /// Returns the row of an n-gram, or the bucket where it belongs. There must
    /// be a free bucket.
    fn probe(&self, ids: &[u32]) -> Result<usize, usize> {
        let hash = ids.iter().fold(0_u64, |hash, id| {
            (hash.rotate_left(5) ^ u64::from(*id)).wrapping_mul(0x517c_c1b7_2722_0a95)
        });
        let mut bucket = ((u128::from(hash) * self.buckets.len() as u128) >> 64) as usize;
        loop {
            let row = self.buckets[bucket];
            if row == FREE {
                return Err(bucket);
            }
            if self.row(row as usize) == ids {
                return Ok(row as usize);
            }
            bucket += 1;
            if bucket == self.buckets.len() {
                bucket = 0;
            }
        }
    }

    /// Makes [`find`](Self::find) work. Returns whether n-grams were repeated; the
    /// last one wins then.
    fn build_index(&mut self) -> bool {
        let rows = self.entries.len();
        self.buckets = vec![FREE; rows + rows / 2 + 1];
        let mut repeated = Vec::new();
        for row in 0..rows {
            match self.probe(self.row(row)) {
                Ok(first) => {
                    self.entries[first] = self.entries[row];
                    repeated.push(row);
                }
                Err(bucket) => self.buckets[bucket] = row as u32,
            }
        }
        if repeated.is_empty() {
            return false;
        }
        let mut unique = Self::new(self.order);
        let mut repeated = repeated.into_iter().peekable();
        for (row, (ids, entry)) in self.iter().enumerate() {
            if repeated.next_if_eq(&row).is_none() {
                unique.ids.extend_from_slice(ids);
                unique.entries.push(entry);
            }
        }
        unique.build_index();
        *self = unique;
        true
    }
}

/// Collects n-grams and gives ids to their words.
#[derive(Debug)]
pub(crate) struct NGramTablesBuilder {
    ids: FastHashMap<String, u32>,
    words: Vec<String>,
    orders: Vec<NGramTable>,
}

/// The result of [`NGramTablesBuilder::finish`].
pub(crate) struct FinishedTables {
    pub(crate) tables: NGramTables,
    /// Ids of the words that have a unigram.
    pub(crate) vocabulary: FastHashMap<String, u32>,
    /// Whether an n-gram occurred more than once.
    pub(crate) repeated: bool,
}

impl NGramTablesBuilder {
    pub(crate) fn new() -> Self {
        let mut builder = Self {
            ids: FastHashMap::default(),
            words: Vec::new(),
            orders: Vec::new(),
        };
        builder.add_word(UNK);
        builder
    }

    fn add_word(&mut self, word: &str) -> Option<u32> {
        let id = u32::try_from(self.words.len()).ok()?;
        self.ids.insert(word.to_owned(), id);
        self.words.push(word.to_owned());
        Some(id)
    }

    /// The id of a word, or `None` if there are too many words.
    pub(crate) fn word_id(&mut self, word: &str) -> Option<u32> {
        match self.ids.get(word) {
            Some(id) => Some(*id),
            None => self.add_word(word),
        }
    }

    /// Adds an n-gram, which must not be empty. Returns `None` if there are too
    /// many.
    pub(crate) fn push(&mut self, ids: &[u32], entry: Entry) -> Option<()> {
        while self.orders.len() < ids.len() {
            self.orders.push(NGramTable::new(self.orders.len() + 1));
        }
        let table = &mut self.orders[ids.len() - 1];
        if table.entries.len() >= FREE as usize {
            return None;
        }
        table.ids.extend_from_slice(ids);
        table.entries.push(entry);
        Some(())
    }

    /// Makes the words with unigrams the vocabulary.
    pub(crate) fn finish(mut self) -> FinishedTables {
        // Number the words with unigrams first, in the order of the unigrams.
        // This only changes ids if unigrams do not come first.
        const NONE: u32 = u32::MAX;
        let mut new_ids = vec![NONE; self.words.len()];
        new_ids[0] = 0;
        let mut next = 1;
        let mut has_unk = false;
        for id in self.orders.first().into_iter().flat_map(|table| &table.ids) {
            has_unk |= *id == 0;
            if new_ids[*id as usize] == NONE {
                new_ids[*id as usize] = next;
                next += 1;
            }
        }
        let known_words = next;
        for id in new_ids.iter_mut().filter(|id| **id == NONE) {
            *id = next;
            next += 1;
        }
        if new_ids.iter().zip(0..).any(|(new, old)| *new != old) {
            for id in self.orders.iter_mut().flat_map(|table| &mut table.ids) {
                *id = new_ids[*id as usize];
            }
            for id in self.ids.values_mut() {
                *id = new_ids[*id as usize];
            }
            let mut words = vec![String::new(); self.words.len()];
            for (word, id) in self.words.into_iter().zip(&new_ids) {
                words[*id as usize] = word;
            }
            self.words = words;
        }
        self.finish_numbered(known_words, has_unk)
    }

    /// Like [`finish`](Self::finish) if the words of the vocabulary already have
    /// the ids below `known_words`. `<unk>` counts even if the model lacks it.
    pub(crate) fn finish_numbered(mut self, known_words: u32, has_unk: bool) -> FinishedTables {
        self.ids
            .retain(|_, id| *id < known_words && (*id != 0 || has_unk));

        let mut repeated = false;
        for table in &mut self.orders {
            table.ids.shrink_to_fit();
            table.entries.shrink_to_fit();
            repeated |= table.build_index();
        }
        FinishedTables {
            tables: NGramTables {
                words: self.words,
                known_words,
                orders: self.orders,
            },
            vocabulary: self.ids,
            repeated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(ngrams: &[(&str, f32)]) -> FinishedTables {
        let mut builder = NGramTablesBuilder::new();
        for (words, prob) in ngrams {
            let ids = words
                .split(' ')
                .map(|word| builder.word_id(word).unwrap())
                .collect::<Vec<_>>();
            let entry = Entry {
                prob: *prob,
                backoff: None,
            };
            builder.push(&ids, entry).unwrap();
        }
        builder.finish()
    }

    #[test]
    fn unigrams_number_the_vocabulary_wherever_they_are() {
        let result = build(&[("x b", -1.0), ("a", -2.0), ("b", -3.0), ("b a", -4.0)]);
        assert_eq!(result.vocabulary.len(), 2);
        assert_eq!((result.vocabulary["a"], result.vocabulary["b"]), (1, 2));
        assert_eq!(result.tables.vocabulary_words(), ["<unk>", "a", "b"]);
        assert_eq!(result.tables.get(&[2, 1]).unwrap().prob, -4.0);
        // "x" has no unigram, so its bigram is kept but not known.
        assert_eq!(result.tables.len(), 4);
        assert_eq!(result.tables.known(2).count(), 1);
        let words = result.tables.words_of(&[3, 2]).collect::<Vec<_>>();
        assert_eq!(words, ["x", "b"]);
        assert!(!result.repeated);
    }

    #[test]
    fn the_last_of_repeated_ngrams_wins() {
        let result = build(&[("a", -1.0), ("b", -2.0), ("a", -3.0), ("c", -4.0)]);
        assert!(result.repeated);
        let probs = result
            .tables
            .iter()
            .map(|(ids, entry)| (ids[0], entry.prob));
        assert_eq!(probs.collect::<Vec<_>>(), [(1, -3.0), (2, -2.0), (3, -4.0)]);
        assert_eq!(result.tables.get(&[3]).unwrap().prob, -4.0);
        assert!(result.tables.get(&[4]).is_none());
    }
}
