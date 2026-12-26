use crate::model::entry::Entry;
use crate::model::error::{KenlmError, Result};

/// The n-grams of one order, with their words from last to first.
///
/// Two words are in the row because they decide most comparisons.
pub(super) struct Rows {
    order: usize,
    rows: Vec<Row>,
    /// The other words of every n-gram, and its backoff if there is one.
    tails: Vec<u32>,
    tail_size: usize,
}

struct Row {
    first_words: u64,
    tail: u32,
    prob: f32,
}

impl Rows {
    pub(super) fn new(order: usize, count: u64, has_backoffs: bool) -> Self {
        let tail_size = order - 2 + usize::from(has_backoffs);
        Self {
            order,
            rows: Vec::with_capacity(count as usize),
            tails: Vec::with_capacity(count as usize * tail_size),
            tail_size,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(super) fn push(
        &mut self,
        mut words: impl Iterator<Item = u32>,
        entry: Entry,
    ) -> Result<()> {
        let (Some(last), Some(before)) = (words.next(), words.next()) else {
            return Err(KenlmError::InvalidBinaryHeader);
        };
        let tail = u32::try_from(self.rows.len()).map_err(|_| KenlmError::InvalidBinaryHeader)?;
        self.rows.push(Row {
            first_words: u64::from(last) << 32 | u64::from(before),
            tail,
            prob: entry.prob,
        });
        self.tails.extend(words);
        if self.tail_size > self.order - 2 {
            self.tails.push(entry.backoff_or_zero().to_bits());
        }
        Ok(())
    }

    /// Fails if an n-gram is repeated.
    pub(super) fn sort(&mut self) -> Result<()> {
        let Self {
            order,
            rows,
            tails,
            tail_size,
        } = self;
        let words = |row: &Row| &tails[row.tail as usize * *tail_size..][..*order - 2];
        rows.sort_unstable_by(|left, right| {
            left.first_words
                .cmp(&right.first_words)
                .then_with(|| words(left).cmp(words(right)))
        });
        let repeated = rows.windows(2).any(|pair| {
            pair[0].first_words == pair[1].first_words && words(&pair[0]) == words(&pair[1])
        });
        if repeated {
            return Err(KenlmError::InvalidBinaryHeader);
        }
        Ok(())
    }

    fn words_after_two(&self, row: usize) -> &[u32] {
        &self.tails[self.rows[row].tail as usize * self.tail_size..][..self.order - 2]
    }

    /// The first word of the n-gram, which the nodes above do not have.
    pub(super) fn word(&self, row: usize) -> u32 {
        match self.words_after_two(row).last() {
            Some(word) => *word,
            None => self.rows[row].first_words as u32,
        }
    }

    pub(super) fn prob(&self, row: usize) -> f32 {
        self.rows[row].prob
    }

    /// Only for orders that have backoffs.
    pub(super) fn backoff(&self, row: usize) -> f32 {
        let end = (self.rows[row].tail as usize + 1) * self.tail_size;
        f32::from_bits(self.tails[end - 1])
    }

    pub(super) fn probs(&self) -> impl Iterator<Item = f32> {
        self.rows.iter().map(|row| row.prob)
    }

    pub(super) fn backoffs(&self) -> impl Iterator<Item = f32> {
        (0..self.len()).map(|row| self.backoff(row))
    }

    pub(super) fn is_child(&self, row: usize, parents: &Parents, parent: usize) -> bool {
        let first_words = self.rows[row].first_words;
        if self.order == 2 {
            return first_words >> 32 == parent as u64;
        }
        let size = self.order - 3;
        first_words == parents.first_words[parent]
            && self.words_after_two(row)[..size] == parents.tails[parent * size..][..size]
    }

    /// Keeps the words, in sorted order.
    pub(super) fn into_parents(self) -> Parents {
        let mut tails = Vec::with_capacity(self.len() * (self.order - 2));
        for row in 0..self.len() {
            tails.extend_from_slice(self.words_after_two(row));
        }
        Parents {
            count: self.len(),
            first_words: self.rows.iter().map(|row| row.first_words).collect(),
            tails,
        }
    }
}

/// The nodes of the order above, sorted.
pub(super) struct Parents {
    count: usize,
    /// Empty for unigrams, whose index is their word.
    first_words: Vec<u64>,
    tails: Vec<u32>,
}

impl Parents {
    pub(super) fn words(count: usize) -> Self {
        Self {
            count,
            first_words: Vec::new(),
            tails: Vec::new(),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.count
    }
}
