use std::collections::HashMap;
use std::io::{BufRead, Write};

use crate::model::binary::shared::{parse_count_line, parse_section_header};
use crate::model::config::Config;
use crate::model::entry::{Entry, FastHashMap, NGramEntry, build_entry_ids_by_order};
use crate::model::error::{KenlmError, Result};
use crate::model::language_model::Model;
use crate::model::vocabulary::Vocabulary;
use crate::text::{ARPA_SEPARATORS, split_arpa_fields};

impl Model {
    /// Reads a model in ARPA format.
    ///
    /// # Errors
    ///
    /// Fails if reading fails or the text is not a valid ARPA model.
    ///
    /// ```
    /// let arpa = "\\data\\
    /// ngram 1=3
    ///
    /// \\1-grams:
    /// -1.0\t<unk>
    /// -0.5\thello
    /// -0.5\tworld
    ///
    /// \\end\\
    /// ";
    /// let model = kenlm_core::Model::from_arpa_reader(arpa.as_bytes())?;
    /// assert_eq!(model.score_sentence("hello world", false, false), -1.0);
    /// # Ok::<_, kenlm_core::KenlmError>(())
    /// ```
    pub fn from_arpa_reader<R: BufRead>(reader: R) -> Result<Self> {
        Self::from_arpa_reader_with_config(reader, &Config::default())
    }

    /// Like [`from_arpa_reader`](Self::from_arpa_reader) with options.
    ///
    /// # Errors
    ///
    /// See [`from_arpa_reader`](Self::from_arpa_reader).
    pub fn from_arpa_reader_with_config<R: BufRead>(reader: R, config: &Config) -> Result<Self> {
        let mut current_order = None;
        let mut expected_counts = HashMap::<usize, usize>::new();
        let mut actual_counts = HashMap::<usize, usize>::new();
        let mut entries = FastHashMap::default();
        let mut unigram_order = Vec::<String>::new();
        let mut max_order = 0usize;
        let mut saw_end = false;

        for (idx, line) in reader.lines().enumerate() {
            let line_no = idx + 1;
            let line = line?;
            let trimmed = line.trim_matches(ARPA_SEPARATORS);
            if trimmed.is_empty() || trimmed == "\\data\\" {
                continue;
            }
            if trimmed == "\\end\\" {
                saw_end = true;
                break;
            }
            if let Some(order) = parse_section_header(trimmed) {
                current_order = Some(order);
                max_order = max_order.max(order);
                continue;
            }
            if let Some((order, count)) =
                parse_count_line(trimmed).map_err(|message| KenlmError::InvalidArpa {
                    line: line_no,
                    message,
                })?
            {
                expected_counts.insert(order, count);
                max_order = max_order.max(order);
                continue;
            }
            if trimmed.starts_with('\\') {
                return Err(KenlmError::InvalidArpa {
                    line: line_no,
                    message: format!("unknown section header {trimmed:?}"),
                });
            }

            let Some(order) = current_order else {
                continue;
            };
            let fields: Vec<&str> = split_arpa_fields(trimmed).collect();
            if fields.len() != order + 1 && fields.len() != order + 2 {
                return Err(KenlmError::InvalidArpa {
                    line: line_no,
                    message: format!(
                        "expected probability, {order} token(s), and optional backoff"
                    ),
                });
            }
            let prob = fields[0]
                .parse::<f32>()
                .map_err(|_| KenlmError::InvalidArpa {
                    line: line_no,
                    message: format!("invalid probability {:?}", fields[0]),
                })?;
            if prob.is_nan() {
                return Err(KenlmError::InvalidArpa {
                    line: line_no,
                    message: "probability is not a number".to_owned(),
                });
            }
            let words = fields[1..=order]
                .iter()
                .map(|word| (*word).to_owned())
                .collect::<Vec<_>>();
            if order == 1 {
                unigram_order.push(words[0].clone());
            }
            let backoff = if fields.len() == order + 2 {
                Some(
                    fields[order + 1]
                        .parse::<f32>()
                        .map_err(|_| KenlmError::InvalidArpa {
                            line: line_no,
                            message: format!("invalid backoff {:?}", fields[order + 1]),
                        })?,
                )
            } else {
                None
            };
            entries.insert(words, Entry { prob, backoff });
            *actual_counts.entry(order).or_insert(0) += 1;
        }

        if !saw_end {
            return Err(KenlmError::InvalidArpa {
                line: 0,
                message: "missing \\end\\ marker".to_owned(),
            });
        }
        for (order, expected) in expected_counts {
            let actual = actual_counts.get(&order).copied().unwrap_or(0);
            if actual != expected {
                return Err(KenlmError::InvalidArpa {
                    line: 0,
                    message: format!(
                        "ngram {order} count mismatch: header declares {expected}, parsed {actual}"
                    ),
                });
            }
        }

        let vocab = Vocabulary::from_unigrams(unigram_order);
        if vocab.is_empty() {
            return Err(KenlmError::EmptyModel);
        }
        let has_unk = vocab.contains("<unk>");
        let entry_ids_by_order = build_entry_ids_by_order(&entries, &vocab);
        log::info!(
            "loaded ARPA model: order={} ngrams={} vocabulary={}",
            max_order,
            entries.len(),
            vocab.len()
        );

        Ok(Self {
            order: max_order,
            entries,
            entry_ids_by_order,
            vocab,
            has_unk,
            unknown_missing_logprob: config.unknown_missing_logprob,
            probing: None,
            trie: None,
        })
    }

    /// Writes the model in ARPA format. Use a buffered writer for files.
    ///
    /// # Errors
    ///
    /// Fails if writing fails or the model comes from a KenLM binary file.
    pub fn write_arpa<W: Write>(&self, mut writer: W) -> Result<()> {
        self.require_entries()?;
        write_arpa_entries(self.order, self.ngrams().iter(), &mut writer)
    }
}

/// Writes n-grams in ARPA format, sorted within each order.
///
/// Use a buffered writer for files.
///
/// # Errors
///
/// Fails if writing fails.
pub fn write_arpa_entries<'a, W, I>(order: usize, entries: I, writer: &mut W) -> Result<()>
where
    W: Write,
    I: IntoIterator<Item = &'a NGramEntry>,
{
    let mut grouped = vec![Vec::<&NGramEntry>::new(); order.max(1)];
    for entry in entries {
        if entry.words.is_empty() {
            continue;
        }
        let idx = entry.words.len() - 1;
        if idx >= grouped.len() {
            grouped.resize_with(idx + 1, Vec::new);
        }
        grouped[idx].push(entry);
    }

    writeln!(writer, "\\data\\")?;
    for (idx, bucket) in grouped.iter().enumerate() {
        if !bucket.is_empty() {
            writeln!(writer, "ngram {}={}", idx + 1, bucket.len())?;
        }
    }
    writeln!(writer)?;

    for (idx, bucket) in grouped.iter_mut().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        writeln!(writer, "\\{}-grams:", idx + 1)?;
        bucket.sort_by(|left, right| left.words.cmp(&right.words));
        for entry in bucket {
            write!(writer, "{}", entry.log_prob)?;
            for (word_idx, word) in entry.words.iter().enumerate() {
                if word_idx == 0 {
                    write!(writer, "\t{word}")?;
                } else {
                    write!(writer, " {word}")?;
                }
            }
            if let Some(backoff) = entry.backoff {
                write!(writer, "\t{backoff}")?;
            }
            writeln!(writer)?;
        }
        writeln!(writer)?;
    }

    writeln!(writer, "\\end\\")?;
    Ok(())
}
