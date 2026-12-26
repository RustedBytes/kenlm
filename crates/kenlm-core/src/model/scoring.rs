use crate::model::binary::probing_score::probing_score_except_backoff;
use crate::model::binary::trie_score::trie_score_except_backoff;
use crate::model::entry::Entry;
use crate::model::error::KenlmError;
use crate::model::language_model::Model;
use crate::model::state::{FullScore, State};
use crate::model::vocabulary::UNK;
use crate::text::split_tokens;

/// Word ids of the current context, most recent word last.
#[derive(Clone, Debug)]
struct Context {
    ids: Vec<u32>,
    /// Backoffs of the n-grams that end the context, by order. Only binary
    /// models use them; they are found while scoring the previous word.
    backoffs: Vec<f32>,
    next_backoffs: Vec<f32>,
    /// Reused for lookups that need the context and the word together.
    scratch: Vec<u32>,
}

/// Scores many sentences faster than the methods of [`Model`], because it keeps
/// its buffers.
///
/// Create one per thread with [`Model::scorer`].
///
/// ```
/// # let arpa = "\\data\\\nngram 1=4\n\n\\1-grams:\n-1\t<unk>\n-1\t<s>\n-1\t</s>\n-1\thello\n\n\\end\\\n";
/// # let model = kenlm_core::Model::from_arpa_reader(arpa.as_bytes())?;
/// let mut scorer = model.scorer();
/// for sentence in ["hello", "hello hello"] {
///     let scores = scorer.full_scores(sentence, true, true);
///     assert_eq!(scores, model.full_scores(sentence, true, true));
/// }
/// # Ok::<_, kenlm_core::KenlmError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Scorer<'a> {
    model: &'a Model,
    context: Context,
    /// Id and backoffs of `<s>`.
    begin: (u32, Vec<f32>),
    scores: Vec<FullScore>,
}

impl Scorer<'_> {
    /// Scores every word of a sentence like [`Model::full_scores`].
    pub fn full_scores(&mut self, sentence: &str, bos: bool, eos: bool) -> &[FullScore] {
        let context = &mut self.context;
        context.ids.clear();
        context.backoffs.clear();
        if bos && self.model.order > 1 {
            context.ids.push(self.begin.0);
            context.backoffs.extend_from_slice(&self.begin.1);
        }
        self.scores.clear();
        let scores = &mut self.scores;
        self.model
            .score_words(context, sentence, eos, |score| scores.push(score));
        scores
    }
}

impl Model {
    /// The context at the beginning of a sentence.
    pub fn begin_sentence_state(&self) -> State {
        State {
            history: vec!["<s>".to_owned()],
        }
    }

    /// An empty context, for text that starts in the middle of a sentence.
    pub fn null_context_state(&self) -> State {
        State::default()
    }

    /// Returns the log10 probability of `word` after the context `input`, and the
    /// context for the word after it.
    ///
    /// Score `</s>` to end a sentence.
    ///
    /// ```
    /// # let arpa = "\\data\\\nngram 1=4\n\n\\1-grams:\n-1\t<unk>\n-1\t<s>\n-1\t</s>\n-1\thello\n\n\\end\\\n";
    /// # let model = kenlm_core::Model::from_arpa_reader(arpa.as_bytes())?;
    /// let mut state = model.begin_sentence_state();
    /// let mut total = 0.0;
    /// for word in ["hello", "</s>"] {
    ///     let (score, next) = model.score(&state, word);
    ///     total += score;
    ///     state = next;
    /// }
    /// assert_eq!(total, model.score_sentence("hello", true, true));
    /// # Ok::<_, kenlm_core::KenlmError>(())
    /// ```
    pub fn score(&self, input: &State, word: &str) -> (f32, State) {
        let (full, next) = self.full_score_with_state(input, word);
        (full.log_prob, next)
    }

    /// Like [`score`](Self::score) with details, but without the next context.
    pub fn full_score(&self, input: &State, word: &str) -> FullScore {
        let mut context = self.context(&input.history);
        self.score_token(&mut context, word).0
    }

    /// Scores `word` and returns the state for scoring the word after it.
    pub fn full_score_with_state(&self, input: &State, word: &str) -> (FullScore, State) {
        let mut context = self.context(&input.history);
        let (full, id) = self.score_token(&mut context, word);
        let known = if id.is_some() { word } else { UNK };
        let keep = self.order.saturating_sub(1);
        let skip = (input.history.len() + 1).saturating_sub(keep);
        let history = input
            .history
            .iter()
            .map(String::as_str)
            .chain([known])
            .skip(skip)
            .map(str::to_owned)
            .collect();
        (full, State { history })
    }

    /// Returns the log10 probability of a sentence.
    ///
    /// [`split_tokens`](crate::split_tokens) finds the words. With `bos` the first
    /// word is scored as the beginning of a sentence, and `eos` adds the score of
    /// the end of the sentence.
    ///
    /// This is faster than calling [`score`](Self::score) for each word.
    pub fn score_sentence(&self, sentence: &str, bos: bool, eos: bool) -> f32 {
        let mut total = 0.0;
        self.for_each_score(sentence, bos, eos, |score| total += score.log_prob);
        total
    }

    /// Scores every word of a sentence.
    ///
    /// The parameters are those of [`score_sentence`](Self::score_sentence). With
    /// `eos` the last score is that of the end of the sentence.
    pub fn full_scores(&self, sentence: &str, bos: bool, eos: bool) -> Vec<FullScore> {
        let mut scores = Vec::new();
        self.for_each_score(sentence, bos, eos, |score| scores.push(score));
        scores
    }

    /// Creates a [`Scorer`] for many sentences.
    pub fn scorer(&self) -> Scorer<'_> {
        let context = self.context(&["<s>"]);
        let id = context.ids.last().copied().unwrap_or(0);
        Scorer {
            model: self,
            begin: (id, context.backoffs.clone()),
            context,
            scores: Vec::new(),
        }
    }

    /// Returns the perplexity of a sentence, including its end and unknown words.
    pub fn perplexity(&self, sentence: &str) -> f64 {
        let mut words = 0_usize;
        let mut total = 0.0;
        self.for_each_score(sentence, true, true, |score| {
            words += 1;
            total += score.log_prob;
        });
        10.0_f64.powf(-f64::from(total) / words as f64)
    }

    fn for_each_score(
        &self,
        sentence: &str,
        bos: bool,
        eos: bool,
        callback: impl FnMut(FullScore),
    ) {
        let mut context = self.context(if bos { &["<s>"] } else { &[] });
        self.score_words(&mut context, sentence, eos, callback);
    }

    fn score_words(
        &self,
        context: &mut Context,
        sentence: &str,
        eos: bool,
        mut callback: impl FnMut(FullScore),
    ) {
        for word in split_tokens(sentence).chain(eos.then_some("</s>")) {
            let (score, id) = self.score_token(context, word);
            context.ids.push(id.unwrap_or(0));
            // Trim rarely instead of shifting the ids for every word.
            let keep = self.order.saturating_sub(1);
            if context.ids.len() > 2 * keep + 16 {
                context.ids.drain(..context.ids.len() - keep);
            }
            callback(score);
        }
    }

    pub(crate) fn score_ngram_words(&self, words: &[String]) -> f32 {
        let Some((word, history)) = words.split_last() else {
            return 0.0;
        };
        let mut context = self.context(history);
        self.score_token(&mut context, word).0.log_prob
    }

    fn context<S: AsRef<str>>(&self, history: &[S]) -> Context {
        let keep = self.order.saturating_sub(1);
        let recent = &history[history.len().saturating_sub(keep)..];
        let mut context = Context {
            ids: Vec::with_capacity(self.order),
            backoffs: Vec::with_capacity(self.order),
            next_backoffs: Vec::with_capacity(self.order),
            scratch: Vec::with_capacity(self.order),
        };
        if let Some((last, before)) = recent.split_last() {
            let id = |word: &S| self.vocab.index(word.as_ref()).unwrap_or(0);
            context.ids.extend(before.iter().map(id));
            let last = id(last);
            if self.probing.is_some() || self.trie.is_some() {
                // Only the backoffs that this leaves in the context matter.
                self.score_ids(&mut context, last);
            }
            context.ids.push(last);
        }
        context
    }

    /// Scores a word and returns its id if the vocabulary has it.
    fn score_token(&self, context: &mut Context, word: &str) -> (FullScore, Option<u32>) {
        let id = self.vocab.index(word);
        let (log_prob, ngram_length) = self.score_ids(context, id.unwrap_or(0));
        let score = FullScore {
            log_prob,
            ngram_length,
            oov: id.is_none() && word != UNK,
        };
        (score, id)
    }

    /// Scores a word and prepares the backoffs for the word after it. The
    /// caller appends the word to the context.
    fn score_ids(&self, context: &mut Context, word: u32) -> (f32, usize) {
        let keep = self.order.saturating_sub(1).min(context.ids.len());
        let recent = &context.ids[context.ids.len() - keep..];
        let recent_first = recent.iter().rev().copied();
        let next = &mut context.next_backoffs;
        let result = if let Some(probing) = &self.probing {
            probing_score_except_backoff(probing, self.order, recent_first, word, next)
        } else if let Some(trie) = &self.trie {
            trie_score_except_backoff(trie, self.order, recent_first, word, next)
        } else {
            let scratch = &mut context.scratch;
            scratch.clear();
            scratch.extend_from_slice(recent);
            scratch.push(word);
            return self.score_entries(scratch);
        };
        match result {
            Ok((prob, matched)) => {
                // Contexts that the matched n-gram does not cover back off, no
                // matter whether it is part of a longer n-gram.
                let backoff = context.backoffs.iter().skip(matched - 1).sum::<f32>();
                std::mem::swap(&mut context.backoffs, &mut context.next_backoffs);
                (prob + backoff, matched)
            }
            Err(error) => {
                context.backoffs.clear();
                self.corrupt_model_score(&error)
            }
        }
    }

    /// Damaged files must not make a word look certain.
    #[cold]
    fn corrupt_model_score(&self, error: &KenlmError) -> (f32, usize) {
        log::error!("cannot score with a corrupt model: {error}");
        (self.unknown_missing_logprob, 0)
    }

    /// Scores the last word of `ngram`, which is at most as long as the order.
    fn score_entries(&self, ngram: &[u32]) -> (f32, usize) {
        let mut backoff = 0.0;
        for start in 0..ngram.len() {
            let candidate = &ngram[start..];
            if let Some(entry) = self.entry_id(candidate) {
                return (backoff + entry.prob, candidate.len());
            }
            if let [context @ .., _] = candidate
                && !context.is_empty()
                && let Some(entry) = self.entry_id(context)
            {
                backoff += entry.backoff_or_zero();
            }
        }
        if ngram.last() == Some(&0) && !self.has_unk {
            return (backoff + self.unknown_missing_logprob, 1);
        }
        (backoff, 0)
    }

    fn entry_id(&self, words: &[u32]) -> Option<Entry> {
        // Without `<unk>` in the vocabulary the id 0 is not a word.
        if !self.has_unk && words.contains(&0) {
            return None;
        }
        self.ngrams.get(words)
    }
}
