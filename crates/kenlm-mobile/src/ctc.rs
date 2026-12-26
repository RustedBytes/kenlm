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
        if labels.names[label] == labels.word_delimiter {
            next.complete_word(model, config);
            if !next.prefix.text.is_empty() && !next.prefix.text.ends_with(' ') {
                next.prefix.text.push(' ');
            }
        } else {
            next.prefix.text.push_str(labels.names[label]);
            next.pending_word.push_str(labels.names[label]);
        }
        next
    }
}

pub(crate) struct Labels<'a> {
    pub(crate) names: &'a [&'a str],
    pub(crate) word_delimiter: &'a str,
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
            for (label, log_prob) in row.iter().enumerate() {
                if label == config.blank_index {
                    continue;
                }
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
