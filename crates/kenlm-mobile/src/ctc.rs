//! CTC prefix beam search with word-level language model fusion.

use std::cmp::Ordering;
use std::collections::HashMap;

use kenlm_core::{Model, State};

use crate::KenlmMobileCtcConfig;

/// Best transcript. Acoustic scores are natural log probabilities.
#[derive(Debug)]
pub(crate) struct Hypothesis {
    pub(crate) text: String,
    pub(crate) acoustic_score: f32,
    pub(crate) lm_score: f32,
    pub(crate) total_score: f32,
}

/// All alignments that spell the same transcript.
///
/// Alignments ending in a blank are kept apart, because only after a blank does
/// repeating the last label emit it again.
#[derive(Clone, Debug)]
struct Beam {
    prefix: Prefix,
    ends_in_blank: f32,
    ends_in_label: f32,
    pending_word: String,
    lm_state: State,
    lm_score: f32,
}

/// The last label tells `a` followed by a delimiter-free gap from `a` followed
/// by a delimiter that added no visible text.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Prefix {
    text: String,
    last_label: Option<usize>,
}

impl Beam {
    fn acoustic_score(&self) -> f32 {
        log_add(self.ends_in_blank, self.ends_in_label)
    }

    fn total_score(&self, config: &KenlmMobileCtcConfig) -> f32 {
        self.acoustic_score() + config.lm_weight * self.lm_score
    }

    fn complete_word(&mut self, model: &Model, config: &KenlmMobileCtcConfig) {
        if self.pending_word.is_empty() {
            return;
        }
        let (score, next) = model.score(&self.lm_state, &self.pending_word);
        self.lm_state = next;
        self.lm_score += score + config.word_insertion_score;
        self.pending_word.clear();
    }

    /// The transcript with one more label and no probability yet.
    fn extended(
        &self,
        model: &Model,
        label: usize,
        labels: &Labels<'_>,
        config: &KenlmMobileCtcConfig,
    ) -> Self {
        let mut next = self.clone();
        next.prefix.last_label = Some(label);
        next.ends_in_blank = f32::NEG_INFINITY;
        next.ends_in_label = f32::NEG_INFINITY;
        let (starts_word, text) = labels.split(label);
        if starts_word {
            next.complete_word(model, config);
            if !next.prefix.text.is_empty() && !next.prefix.text.ends_with(' ') {
                next.prefix.text.push(' ');
            }
        }
        next.prefix.text.push_str(text);
        next.pending_word.push_str(text);
        next
    }
}

pub(crate) struct Labels<'a> {
    pub(crate) names: &'a [&'a str],
    pub(crate) word_delimiter: &'a str,
}

impl Labels<'_> {
    /// Whether `label` ends the current word, and the text it adds after that.
    ///
    /// The delimiter alone ends a word, as `|` does for letters. A label that
    /// starts with the delimiter, as SentencePiece pieces such as `▁word` start
    /// with `▁`, ends the current word and starts the next one with the rest.
    fn split(&self, label: usize) -> (bool, &str) {
        let name = self.names[label];
        match name.strip_prefix(self.word_delimiter) {
            Some(rest) if !self.word_delimiter.is_empty() || name.is_empty() => (true, rest),
            _ => (false, name),
        }
    }
}

/// Beams of one time step, merged by prefix.
#[derive(Default)]
struct Candidates {
    beams: Vec<Beam>,
    positions: HashMap<Prefix, usize>,
}

impl Candidates {
    fn entry(&mut self, beam: Beam) -> &mut Beam {
        let position = *self
            .positions
            .entry(beam.prefix.clone())
            .or_insert(self.beams.len());
        if position == self.beams.len() {
            self.beams.push(beam);
        }
        &mut self.beams[position]
    }
}

/// Decodes rows of `labels.names.len()` log probabilities.
///
/// `config` must have been validated and `emissions` must be finite.
pub(crate) fn decode(
    model: &Model,
    emissions: &[f32],
    labels: &Labels<'_>,
    config: &KenlmMobileCtcConfig,
) -> Option<Hypothesis> {
    let mut beams = vec![Beam {
        prefix: Prefix {
            text: String::new(),
            last_label: None,
        },
        ends_in_blank: 0.0,
        ends_in_label: f32::NEG_INFINITY,
        pending_word: String::new(),
        lm_state: if config.bos {
            model.begin_sentence_state()
        } else {
            model.null_context_state()
        },
        lm_score: 0.0,
    }];
    for row in emissions.chunks_exact(labels.names.len()) {
        let likely = likely_labels(row, config);
        let mut candidates = Candidates::default();
        for beam in &beams {
            let acoustic_score = beam.acoustic_score();
            // Same transcript: another blank, or the last label held longer.
            let mut unchanged = beam.clone();
            unchanged.ends_in_blank = f32::NEG_INFINITY;
            unchanged.ends_in_label = f32::NEG_INFINITY;
            let same = candidates.entry(unchanged);
            let blank_score = acoustic_score + row[config.blank_index];
            same.ends_in_blank = log_add(same.ends_in_blank, blank_score);
            if let Some(last) = beam.prefix.last_label {
                same.ends_in_label = log_add(same.ends_in_label, beam.ends_in_label + row[last]);
            }
            for &label in &likely {
                let log_prob = row[label];
                let before = if beam.prefix.last_label == Some(label) {
                    beam.ends_in_blank
                } else {
                    acoustic_score
                };
                if before == f32::NEG_INFINITY {
                    continue;
                }
                let next = candidates.entry(beam.extended(model, label, labels, config));
                next.ends_in_label = log_add(next.ends_in_label, before + log_prob);
            }
        }
        beams = candidates.beams;
        beams.sort_by(|left, right| compare(left, right, config));
        beams.truncate(config.beam_width);
    }
    finish(model, beams, config)
}

/// Labels other than the blank worth adding at this time step: those with at
/// least `min_label_log_prob`, and always the most likely one.
///
/// Trying every label of a large vocabulary for every beam makes the search
/// slower than real time, though nearly all of them are hopeless.
fn likely_labels(row: &[f32], config: &KenlmMobileCtcConfig) -> Vec<usize> {
    let best = row
        .iter()
        .enumerate()
        .filter(|&(label, _)| label != config.blank_index)
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(label, _)| label);
    (0..row.len())
        .filter(|&label| {
            label != config.blank_index
                && (row[label] >= config.min_label_log_prob || Some(label) == best)
        })
        .collect()
}

/// Completes the last words and picks the best transcript.
fn finish(model: &Model, beams: Vec<Beam>, config: &KenlmMobileCtcConfig) -> Option<Hypothesis> {
    let mut candidates = Candidates::default();
    for mut beam in beams {
        beam.complete_word(model, config);
        if config.eos {
            let (score, next) = model.score(&beam.lm_state, model.vocabulary().end_sentence());
            beam.lm_state = next;
            beam.lm_score += score;
        }
        // A trailing delimiter makes no difference any more.
        beam.prefix = Prefix {
            text: beam.prefix.text.trim_matches(' ').to_owned(),
            last_label: None,
        };
        let (ends_in_blank, ends_in_label) = (beam.ends_in_blank, beam.ends_in_label);
        beam.ends_in_blank = f32::NEG_INFINITY;
        beam.ends_in_label = f32::NEG_INFINITY;
        let merged = candidates.entry(beam);
        merged.ends_in_blank = log_add(merged.ends_in_blank, ends_in_blank);
        merged.ends_in_label = log_add(merged.ends_in_label, ends_in_label);
    }
    candidates
        .beams
        .into_iter()
        .min_by(|left, right| compare(left, right, config))
        .map(|beam| Hypothesis {
            acoustic_score: beam.acoustic_score(),
            total_score: beam.total_score(config),
            lm_score: beam.lm_score,
            text: beam.prefix.text,
        })
}

/// Orders better beams first and breaks ties by text to stay deterministic.
fn compare(left: &Beam, right: &Beam, config: &KenlmMobileCtcConfig) -> Ordering {
    right
        .total_score(config)
        .total_cmp(&left.total_score(config))
        .then_with(|| left.prefix.cmp(&right.prefix))
}

/// `ln(exp(left) + exp(right))`
fn log_add(left: f32, right: f32) -> f32 {
    let (high, low) = if left >= right {
        (left, right)
    } else {
        (right, left)
    };
    if low == f32::NEG_INFINITY {
        high
    } else {
        high + (low - high).exp().ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LABELS: Labels<'static> = Labels {
        names: &["<blank>", "a", "b", "|"],
        word_delimiter: "|",
    };

    fn model() -> Model {
        Model::load("../../lm/test.arpa").unwrap()
    }

    fn acoustic_only(beam_width: usize) -> KenlmMobileCtcConfig {
        KenlmMobileCtcConfig {
            beam_width,
            lm_weight: 0.0,
            ..KenlmMobileCtcConfig::default()
        }
    }

    fn log_rows(rows: &[[f32; 4]]) -> Vec<f32> {
        rows.iter().flatten().map(|value| value.ln()).collect()
    }

    /// Sums over all alignments, which is what the beam search approximates.
    fn exhaustive(rows: &[[f32; 4]]) -> HashMap<String, f32> {
        let mut result = HashMap::new();
        for code in 0..4_usize.pow(rows.len() as u32) {
            let (mut rest, mut probability) = (code, 1.0);
            let (mut text, mut last) = (String::new(), 0);
            for row in rows {
                let label = rest % 4;
                rest /= 4;
                probability *= row[label];
                if label != last && label != 0 {
                    text.push_str(if label == 3 { " " } else { LABELS.names[label] });
                }
                last = label;
            }
            let text = text
                .split(' ')
                .filter(|word| !word.is_empty())
                .collect::<Vec<_>>();
            *result.entry(text.join(" ")).or_insert(0.0) += probability;
        }
        result
    }

    /// SentencePiece-style pieces: `▁` starts a word.
    const PIECES: Labels<'static> = Labels {
        names: &["<blank>", "\u{2581}a", "b", "\u{2581}", "a"],
        word_delimiter: "\u{2581}",
    };

    fn one_hot(labels: &[usize], width: usize) -> Vec<f32> {
        labels
            .iter()
            .flat_map(|&label| (0..width).map(move |i| if i == label { 0.0 } else { -30.0 }))
            .collect()
    }

    #[test]
    fn labels_starting_with_the_delimiter_start_words() {
        assert_eq!(PIECES.split(1), (true, "a"));
        assert_eq!(PIECES.split(2), (false, "b"));
        assert_eq!(PIECES.split(3), (true, ""));
        // ▁a b ▁a ▁ a b: "ab", "a", "ab"
        let emissions = one_hot(&[1, 2, 0, 1, 3, 4, 2], 5);
        let best = decode(&model(), &emissions, &PIECES, &acoustic_only(4)).unwrap();
        assert_eq!(best.text, "ab a ab");
    }

    #[test]
    fn pieces_score_whole_words_with_the_model() {
        // "▁a b" is the word "ab"; the same text spelt with letters and "|"
        // must get the same language model score.
        let pieces = decode(
            &model(),
            &one_hot(&[1, 2, 0, 1], 5),
            &PIECES,
            &acoustic_only(4),
        )
        .unwrap();
        let letters = decode(
            &model(),
            &one_hot(&[1, 2, 3, 1], 4),
            &LABELS,
            &acoustic_only(4),
        )
        .unwrap();
        assert_eq!(pieces.text, "ab a");
        assert_eq!(letters.text, "ab a");
        assert!((pieces.lm_score - letters.lm_score).abs() < 1e-5);
        assert!(pieces.lm_score.is_finite());
    }

    #[test]
    fn an_empty_label_adds_nothing() {
        let labels = Labels {
            names: &["<blank>", "\u{2581}a", ""],
            word_delimiter: "\u{2581}",
        };
        assert_eq!(labels.split(2), (false, ""));
        let best = decode(
            &model(),
            &one_hot(&[1, 2, 1], 3),
            &labels,
            &acoustic_only(4),
        )
        .unwrap();
        assert_eq!(best.text, "a a");
    }

    #[test]
    fn prunes_unlikely_labels_but_keeps_the_best() {
        let config = KenlmMobileCtcConfig {
            min_label_log_prob: 0.25f32.ln(),
            ..KenlmMobileCtcConfig::default()
        };
        let row = log_rows(&[[0.5, 0.3, 0.1, 0.1]]);
        assert_eq!(likely_labels(&row, &config), vec![1]);
        let row = log_rows(&[[0.8, 0.1, 0.06, 0.04]]);
        assert_eq!(
            likely_labels(&row, &config),
            vec![1],
            "the best label stays"
        );
        let all = KenlmMobileCtcConfig {
            min_label_log_prob: f32::NEG_INFINITY,
            ..config
        };
        assert_eq!(likely_labels(&row, &all), vec![1, 2, 3]);
    }

    #[test]
    fn sums_alignments_of_the_same_transcript() {
        // The single best alignment is all blanks (0.36), but "a" has 0.64.
        let rows = [[0.6, 0.398, 0.001, 0.001]; 2];
        let best = decode(&model(), &log_rows(&rows), &LABELS, &acoustic_only(8)).unwrap();
        assert_eq!(best.text, "a");
    }

    #[test]
    fn wide_beam_matches_exhaustive_search() {
        let rows = [
            [0.30, 0.40, 0.20, 0.10],
            [0.35, 0.30, 0.15, 0.20],
            [0.25, 0.25, 0.30, 0.20],
            [0.40, 0.35, 0.15, 0.10],
            [0.20, 0.30, 0.30, 0.20],
        ];
        let expected = exhaustive(&rows);
        let (text, probability) = expected
            .iter()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap();
        let best = decode(&model(), &log_rows(&rows), &LABELS, &acoustic_only(10_000)).unwrap();
        assert_eq!(best.text, *text);
        assert!((best.acoustic_score.exp() - probability).abs() < 1e-5);
    }
}
