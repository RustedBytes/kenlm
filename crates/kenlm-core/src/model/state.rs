/// The words that precede the next word to score.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct State {
    pub(crate) history: Vec<String>,
}

impl State {
    /// Creates a state without any context.
    pub fn new() -> Self {
        Self::default()
    }

    /// The words of the context, oldest first.
    ///
    /// Words missing from the vocabulary appear as `<unk>`.
    pub fn history(&self) -> &[String] {
        &self.history
    }
}

/// Score of one word with details about the match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullScore {
    /// Log10 probability of the word in its context.
    pub log_prob: f32,
    /// Number of words in the longest n-gram that matched.
    pub ngram_length: usize,
    /// Whether the word is missing from the vocabulary (out of vocabulary).
    pub oov: bool,
}
