use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read, Write};
use std::path::Path;

use kenlm_core::{Model, NGramEntry, write_arpa_entries};

const INTERMEDIATE_HEADER: &str = "KenLM intermediate binary file";
const INTERMEDIATE_PAYLOAD_PB: &str = "pb";

/// Error of interpolating models.
#[derive(Debug, thiserror::Error)]
pub enum InterpolateError {
    /// No model was given.
    #[error("at least one model is required")]
    EmptyModels,
    /// No weight was given.
    #[error("at least one weight is required")]
    EmptyWeights,
    /// Every model needs one weight.
    #[error("number of weights must match number of models")]
    WeightCountMismatch,
    /// A weight is not finite.
    #[error("weight {index} must be finite, got {weight}")]
    InvalidWeight {
        /// Position of the weight from 0.
        index: usize,
        /// The weight given.
        weight: f64,
    },
    /// A weight is negative.
    #[error("weight {index} must be non-negative, got {weight}")]
    NegativeWeight {
        /// Position of the weight from 0.
        index: usize,
        /// The weight given.
        weight: f64,
    },
    /// All weights are zero.
    #[error("weight sum must be positive")]
    NonPositiveWeightSum,
    /// Tuning needs text.
    #[error("heldout text must contain at least one token")]
    EmptyHeldout,
    /// Reading an intermediate file failed.
    #[error("failed to read intermediate file {path}: {source}")]
    IntermediateRead {
        /// Path of the file.
        path: String,
        /// Reason of the failure.
        #[source]
        source: std::io::Error,
    },
    /// Writing an intermediate file failed.
    #[error("failed to write intermediate file {path}: {source}")]
    IntermediateWrite {
        /// Path of the file.
        path: String,
        /// Reason of the failure.
        #[source]
        source: std::io::Error,
    },
    /// An intermediate file is damaged.
    #[error("invalid intermediate model {path}: {message}")]
    InvalidIntermediate {
        /// Path of the file.
        path: String,
        /// What is wrong.
        message: String,
    },
    /// A model cannot list its n-grams.
    #[error("cannot read the n-grams of a model: {0}")]
    Model(#[from] kenlm_core::KenlmError),
    /// An intermediate file does not contain a valid model.
    #[error("failed to convert intermediate model {path} to ARPA model: {message}")]
    IntermediateModelConversion {
        /// Base path of the files.
        path: String,
        /// What is wrong.
        message: String,
    },
}

/// Result with an [`InterpolateError`].
pub type Result<T> = std::result::Result<T, InterpolateError>;

/// Scales weights so that their sum is 1.
///
/// # Errors
///
/// Fails if there are no weights, if one is negative or not finite, or if all
/// are zero.
///
/// ```
/// let weights = kenlm_interpolate::normalize_weights(&[1.0, 3.0])?;
/// assert_eq!(weights, [0.25, 0.75]);
/// # Ok::<_, kenlm_interpolate::InterpolateError>(())
/// ```
pub fn normalize_weights(weights: &[f64]) -> Result<Vec<f64>> {
    if weights.is_empty() {
        return Err(InterpolateError::EmptyWeights);
    }

    for (index, weight) in weights.iter().copied().enumerate() {
        if !weight.is_finite() {
            return Err(InterpolateError::InvalidWeight { index, weight });
        }
        if weight < 0.0 {
            return Err(InterpolateError::NegativeWeight { index, weight });
        }
    }

    let weight_sum = weights.iter().sum::<f64>();
    if weight_sum <= 0.0 {
        return Err(InterpolateError::NonPositiveWeightSum);
    }

    Ok(weights
        .iter()
        .map(|weight| weight / weight_sum)
        .collect::<Vec<_>>())
}

/// Finds the weights that give held-out sentences the highest probability.
///
/// # Errors
///
/// Fails if there are no models or no sentences.
pub fn tune_weights_from_heldout<'a, I, S>(models: &[Model], heldout: I) -> Result<Vec<f64>>
where
    I: IntoIterator<Item = &'a S>,
    S: AsRef<str> + ?Sized + 'a,
{
    if models.is_empty() {
        return Err(InterpolateError::EmptyModels);
    }

    let heldout = heldout
        .into_iter()
        .map(|sentence| sentence.as_ref().to_owned())
        .collect::<Vec<_>>();
    optimize_weights_from_heldout(models, &heldout, OptimizerConfig::default())
}

/// Options of [`optimize_weights_from_heldout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptimizerConfig {
    /// Maximum number of steps. Defaults to 100.
    pub max_iterations: usize,
    /// Stop when no weight changes by more than this. Defaults to 1e-8.
    pub convergence_tolerance: f64,
    /// Smallest value of a weight before normalization. Defaults to 1e-12.
    pub floor: f64,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            convergence_tolerance: 1.0e-8,
            floor: 1.0e-12,
        }
    }
}

/// Like [`tune_weights_from_heldout`] with options.
///
/// The weights come from expectation maximization.
///
/// # Errors
///
/// Fails if there are no models or no sentences.
pub fn optimize_weights_from_heldout(
    models: &[Model],
    heldout: &[String],
    config: OptimizerConfig,
) -> Result<Vec<f64>> {
    if models.is_empty() {
        return Err(InterpolateError::EmptyModels);
    }

    let token_probabilities = heldout_token_probabilities(models, heldout);
    if token_probabilities.is_empty() {
        return Err(InterpolateError::EmptyHeldout);
    }
    log::info!(
        "tuning interpolation weights: models={} heldout_sentences={} heldout_tokens={}",
        models.len(),
        heldout.len(),
        token_probabilities.len()
    );

    let model_count = models.len();
    let mut weights = vec![1.0 / model_count as f64; model_count];
    let floor = config.floor.max(0.0);
    for iteration in 0..config.max_iterations.max(1) {
        let mut expected = vec![0.0; model_count];
        for token in &token_probabilities {
            let mixture = token
                .iter()
                .zip(weights.iter())
                .map(|(probability, weight)| probability * weight)
                .sum::<f64>()
                .max(f64::MIN_POSITIVE);
            for (idx, probability) in token.iter().copied().enumerate() {
                expected[idx] += weights[idx] * probability / mixture;
            }
        }
        for value in &mut expected {
            *value = (*value).max(floor);
        }
        let next = normalize_weights(&expected)?;
        let max_delta = weights
            .iter()
            .zip(next.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);
        weights = next;
        if max_delta <= config.convergence_tolerance {
            log::info!(
                "interpolation weight tuning converged: iterations={} max_delta={}",
                iteration + 1,
                max_delta
            );
            break;
        }
    }
    log::info!("tuned interpolation weights: {weights:?}");
    Ok(weights)
}

fn heldout_token_probabilities(models: &[Model], heldout: &[String]) -> Vec<Vec<f64>> {
    let mut rows = Vec::new();
    for sentence in heldout {
        let per_model = models
            .iter()
            .map(|model| {
                model
                    .full_scores(sentence, true, true)
                    .into_iter()
                    .map(|score| 10_f64.powf(f64::from(score.log_prob)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let Some(token_count) = per_model.first().map(Vec::len) else {
            continue;
        };
        for token_idx in 0..token_count {
            rows.push(
                per_model
                    .iter()
                    .map(|scores| scores.get(token_idx).copied().unwrap_or(f64::MIN_POSITIVE))
                    .collect::<Vec<_>>(),
            );
        }
    }
    rows
}

/// Averages the probabilities of models and computes new backoffs.
///
/// Weights are normalized. An n-gram that a model lacks counts as having
/// probability 0 there, without backing off, so this works best for models with
/// similar n-grams.
///
/// The models must come from ARPA files, Rust caches or KenLM tries with
/// vocabulary strings, because KenLM hash tables hold no n-grams.
///
/// # Errors
///
/// Fails if there are no models, the weights are invalid or a model cannot
/// list its n-grams.
pub fn linear_interpolate(models: &[Model], weights: &[f64]) -> Result<Vec<NGramEntry>> {
    if models.is_empty() {
        return Err(InterpolateError::EmptyModels);
    }
    if models.len() != weights.len() {
        return Err(InterpolateError::WeightCountMismatch);
    }

    let normalized = normalize_weights(weights)?;
    log::info!(
        "linearly interpolating ARPA models: models={} weights={:?}",
        models.len(),
        normalized
    );
    let mut by_ngram = BTreeMap::<Vec<String>, f64>::new();
    for (model, weight) in models.iter().zip(normalized.iter().copied()) {
        for entry in model.ngrams()? {
            let probability = 10_f64.powf(f64::from(entry.log_prob));
            *by_ngram.entry(entry.words).or_insert(0.0) += weight * probability;
        }
    }

    let entries = normalized_interpolated_entries(by_ngram);
    log::info!("interpolated ARPA entries: entries={}", entries.len());
    Ok(entries)
}

/// Contents of KenLM intermediate files.
#[derive(Clone, Debug, PartialEq)]
pub struct IntermediateModel {
    /// Length of the longest n-grams.
    pub order: usize,
    /// Number of n-grams of every order, starting with unigrams.
    pub counts: Vec<u64>,
    /// All n-grams.
    pub entries: Vec<NGramEntry>,
}

/// Writes KenLM intermediate files, whose names start with `base`.
///
/// # Errors
///
/// Fails if a file cannot be written.
pub fn write_intermediate<P: AsRef<Path>>(
    base: P,
    order: usize,
    entries: &[NGramEntry],
) -> Result<()> {
    let base = base.as_ref();
    let base_display = base.display().to_string();
    let vocab = intermediate_vocab(entries);
    let ids = vocab
        .iter()
        .enumerate()
        .map(|(idx, word)| (word.clone(), idx as u32))
        .collect::<BTreeMap<_, _>>();
    let mut by_order = vec![Vec::<&NGramEntry>::new(); order];
    for entry in entries {
        if entry.words.is_empty() || entry.words.len() > order {
            continue;
        }
        by_order[entry.words.len() - 1].push(entry);
    }
    for bucket in &mut by_order {
        bucket.sort_by(|left, right| left.words.cmp(&right.words));
    }
    let counts = by_order
        .iter()
        .map(|bucket| bucket.len() as u64)
        .collect::<Vec<_>>();
    log::info!(
        "writing KenLM intermediate files: base={} order={} entries={} vocabulary={}",
        base.display(),
        order,
        entries.len(),
        vocab.len()
    );

    let metadata_path = intermediate_path(base, "kenlm_intermediate");
    let mut metadata =
        fs::File::create(&metadata_path).map_err(|source| InterpolateError::IntermediateWrite {
            path: metadata_path.display().to_string(),
            source,
        })?;
    writeln!(metadata, "{INTERMEDIATE_HEADER}").map_err(|source| {
        InterpolateError::IntermediateWrite {
            path: metadata_path.display().to_string(),
            source,
        }
    })?;
    write!(metadata, "Counts").map_err(|source| InterpolateError::IntermediateWrite {
        path: metadata_path.display().to_string(),
        source,
    })?;
    for count in &counts {
        write!(metadata, " {count}").map_err(|source| InterpolateError::IntermediateWrite {
            path: metadata_path.display().to_string(),
            source,
        })?;
    }
    writeln!(metadata, "\nPayload {INTERMEDIATE_PAYLOAD_PB}").map_err(|source| {
        InterpolateError::IntermediateWrite {
            path: metadata_path.display().to_string(),
            source,
        }
    })?;

    let vocab_path = intermediate_path(base, "vocab");
    let mut vocab_file =
        fs::File::create(&vocab_path).map_err(|source| InterpolateError::IntermediateWrite {
            path: vocab_path.display().to_string(),
            source,
        })?;
    for word in &vocab {
        vocab_file.write_all(word.as_bytes()).map_err(|source| {
            InterpolateError::IntermediateWrite {
                path: vocab_path.display().to_string(),
                source,
            }
        })?;
        vocab_file
            .write_all(&[0])
            .map_err(|source| InterpolateError::IntermediateWrite {
                path: vocab_path.display().to_string(),
                source,
            })?;
    }

    for (idx, bucket) in by_order.iter().enumerate() {
        let order = idx + 1;
        let path = intermediate_order_path(base, order);
        let mut file =
            fs::File::create(&path).map_err(|source| InterpolateError::IntermediateWrite {
                path: path.display().to_string(),
                source,
            })?;
        for entry in bucket {
            for word in &entry.words {
                let Some(id) = ids.get(word).copied() else {
                    return Err(InterpolateError::InvalidIntermediate {
                        path: base_display,
                        message: format!("word {word:?} missing from generated vocab"),
                    });
                };
                file.write_all(&id.to_le_bytes()).map_err(|source| {
                    InterpolateError::IntermediateWrite {
                        path: path.display().to_string(),
                        source,
                    }
                })?;
            }
            file.write_all(&entry.log_prob.to_le_bytes())
                .map_err(|source| InterpolateError::IntermediateWrite {
                    path: path.display().to_string(),
                    source,
                })?;
            file.write_all(&entry.backoff.unwrap_or(0.0).to_le_bytes())
                .map_err(|source| InterpolateError::IntermediateWrite {
                    path: path.display().to_string(),
                    source,
                })?;
        }
    }
    log::info!(
        "wrote KenLM intermediate files: base={} counts={:?}",
        base.display(),
        counts
    );
    Ok(())
}

/// Reads KenLM intermediate files, whose names start with `base`.
///
/// # Errors
///
/// Fails if a file cannot be read or is damaged.
pub fn read_intermediate<P: AsRef<Path>>(base: P) -> Result<IntermediateModel> {
    let base = base.as_ref();
    log::info!("reading KenLM intermediate files: base={}", base.display());
    let metadata_path = intermediate_path(base, "kenlm_intermediate");
    let metadata = fs::read_to_string(&metadata_path).map_err(|source| {
        InterpolateError::IntermediateRead {
            path: metadata_path.display().to_string(),
            source,
        }
    })?;
    let mut lines = metadata.lines();
    match lines.next() {
        Some(INTERMEDIATE_HEADER) => {}
        _ => {
            return Err(InterpolateError::InvalidIntermediate {
                path: metadata_path.display().to_string(),
                message: "missing KenLM intermediate header".to_owned(),
            });
        }
    }
    let counts_line = lines
        .next()
        .ok_or_else(|| InterpolateError::InvalidIntermediate {
            path: metadata_path.display().to_string(),
            message: "missing Counts line".to_owned(),
        })?;
    let counts = parse_counts_line(&metadata_path, counts_line)?;
    let payload_line = lines
        .next()
        .ok_or_else(|| InterpolateError::InvalidIntermediate {
            path: metadata_path.display().to_string(),
            message: "missing Payload line".to_owned(),
        })?;
    if payload_line != format!("Payload {INTERMEDIATE_PAYLOAD_PB}") {
        return Err(InterpolateError::InvalidIntermediate {
            path: metadata_path.display().to_string(),
            message: format!("unsupported payload line {payload_line:?}"),
        });
    }
    let order = counts.len();
    if order == 0 {
        return Err(InterpolateError::InvalidIntermediate {
            path: metadata_path.display().to_string(),
            message: "empty Counts line".to_owned(),
        });
    }

    let vocab_path = intermediate_path(base, "vocab");
    let vocab_bytes =
        fs::read(&vocab_path).map_err(|source| InterpolateError::IntermediateRead {
            path: vocab_path.display().to_string(),
            source,
        })?;
    let vocab = parse_intermediate_vocab(&vocab_path, &vocab_bytes)?;

    let mut entries = Vec::new();
    for (idx, expected_count) in counts.iter().copied().enumerate() {
        let order = idx + 1;
        let path = intermediate_order_path(base, order);
        let mut bytes = Vec::new();
        fs::File::open(&path)
            .map_err(|source| InterpolateError::IntermediateRead {
                path: path.display().to_string(),
                source,
            })?
            .read_to_end(&mut bytes)
            .map_err(|source| InterpolateError::IntermediateRead {
                path: path.display().to_string(),
                source,
            })?;
        let record_size = order * 4 + 8;
        if bytes.len() % record_size != 0 {
            return Err(InterpolateError::InvalidIntermediate {
                path: path.display().to_string(),
                message: "order file size is not a whole number of records".to_owned(),
            });
        }
        let actual_count = bytes.len() / record_size;
        if actual_count as u64 != expected_count {
            return Err(InterpolateError::InvalidIntermediate {
                path: path.display().to_string(),
                message: format!("expected {expected_count} records, found {actual_count}"),
            });
        }
        for record in bytes.chunks_exact(record_size) {
            let mut words = Vec::with_capacity(order);
            for word_offset in 0..order {
                let start = word_offset * 4;
                let id = u32::from_le_bytes(record[start..start + 4].try_into().unwrap()) as usize;
                let Some(word) = vocab.get(id) else {
                    return Err(InterpolateError::InvalidIntermediate {
                        path: path.display().to_string(),
                        message: format!("vocab id {id} is out of range"),
                    });
                };
                words.push(word.clone());
            }
            let payload = order * 4;
            let log_prob = f32::from_le_bytes(record[payload..payload + 4].try_into().unwrap());
            let backoff = f32::from_le_bytes(record[payload + 4..payload + 8].try_into().unwrap());
            entries.push(NGramEntry {
                words,
                log_prob,
                backoff: (backoff != 0.0).then_some(backoff),
            });
        }
    }

    log::info!(
        "read KenLM intermediate files: base={} order={} counts={:?} entries={}",
        base.display(),
        order,
        counts,
        entries.len()
    );
    Ok(IntermediateModel {
        order,
        counts,
        entries,
    })
}

/// Like [`linear_interpolate`] for intermediate files.
///
/// # Errors
///
/// Fails if files are damaged or the weights are invalid.
pub fn linear_interpolate_intermediate<P: AsRef<Path>>(
    bases: &[P],
    weights: &[f64],
) -> Result<Vec<NGramEntry>> {
    if bases.is_empty() {
        return Err(InterpolateError::EmptyModels);
    }
    if bases.len() != weights.len() {
        return Err(InterpolateError::WeightCountMismatch);
    }
    let normalized = normalize_weights(weights)?;
    log::info!(
        "linearly interpolating intermediate models: models={} weights={:?}",
        bases.len(),
        normalized
    );
    let mut by_ngram = BTreeMap::<Vec<String>, f64>::new();
    for (base, weight) in bases.iter().zip(normalized.iter().copied()) {
        let model = read_intermediate(base)?;
        for entry in model.entries {
            let probability = 10_f64.powf(f64::from(entry.log_prob));
            *by_ngram.entry(entry.words).or_insert(0.0) += weight * probability;
        }
    }
    let entries = normalized_interpolated_entries(by_ngram);
    log::info!(
        "interpolated intermediate entries: entries={}",
        entries.len()
    );
    Ok(entries)
}

fn normalized_interpolated_entries(probabilities: BTreeMap<Vec<String>, f64>) -> Vec<NGramEntry> {
    let max_order = probabilities.keys().map(Vec::len).max().unwrap_or(1);
    let mut child_mass = BTreeMap::<Vec<String>, f64>::new();
    let mut lower_child_mass = BTreeMap::<Vec<String>, f64>::new();
    for (words, probability) in &probabilities {
        if words.len() <= 1 {
            continue;
        }
        let context = words[..words.len() - 1].to_vec();
        *child_mass.entry(context.clone()).or_insert(0.0) += *probability;
        let suffix = words[1..].to_vec();
        let lower_probability = probabilities
            .get(&suffix)
            .copied()
            .unwrap_or(f64::MIN_POSITIVE);
        *lower_child_mass.entry(context).or_insert(0.0) += lower_probability;
    }

    probabilities
        .iter()
        .map(|(words, probability)| {
            let backoff = if words.len() < max_order {
                let used = child_mass
                    .get(words)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                let lower_used = lower_child_mass
                    .get(words)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                let numerator = (1.0 - used).max(0.0);
                let denominator = (1.0 - lower_used).max(0.0);
                if numerator > 0.0 && denominator > 0.0 {
                    Some((numerator / denominator).log10() as f32)
                } else {
                    None
                }
            } else {
                None
            };
            NGramEntry {
                words: words.clone(),
                log_prob: probability.max(f64::MIN_POSITIVE).log10() as f32,
                backoff,
            }
        })
        .collect()
}

/// Loads intermediate files as a model for scoring.
///
/// # Errors
///
/// Fails if a file cannot be read or is damaged.
pub fn model_from_intermediate<P: AsRef<Path>>(base: P) -> Result<Model> {
    let base = base.as_ref();
    let intermediate = read_intermediate(base)?;
    let mut arpa = Vec::new();
    write_arpa_entries(intermediate.order, intermediate.entries.iter(), &mut arpa).map_err(
        |error| InterpolateError::IntermediateModelConversion {
            path: base.display().to_string(),
            message: error.to_string(),
        },
    )?;
    Model::from_arpa_reader(Cursor::new(arpa)).map_err(|error| {
        InterpolateError::IntermediateModelConversion {
            path: base.display().to_string(),
            message: error.to_string(),
        }
    })
}

/// Like [`tune_weights_from_heldout`] for intermediate files.
///
/// # Errors
///
/// Fails if files are damaged or there are no sentences.
pub fn tune_weights_from_intermediate_heldout<'a, P, I, S>(
    bases: &[P],
    heldout: I,
) -> Result<Vec<f64>>
where
    P: AsRef<Path>,
    I: IntoIterator<Item = &'a S>,
    S: AsRef<str> + ?Sized + 'a,
{
    if bases.is_empty() {
        return Err(InterpolateError::EmptyModels);
    }
    let mut models = Vec::with_capacity(bases.len());
    for base in bases {
        models.push(model_from_intermediate(base)?);
    }
    tune_weights_from_heldout(&models, heldout)
}

fn intermediate_vocab(entries: &[NGramEntry]) -> Vec<String> {
    let mut vocab = Vec::<String>::new();
    let mut seen = BTreeMap::<String, ()>::new();
    for special in ["<unk>", "<s>", "</s>"] {
        if entries
            .iter()
            .any(|entry| entry.words.iter().any(|word| word == special))
        {
            vocab.push(special.to_owned());
            seen.insert(special.to_owned(), ());
        }
    }
    for entry in entries {
        for word in &entry.words {
            if !seen.contains_key(word) {
                seen.insert(word.clone(), ());
                vocab.push(word.clone());
            }
        }
    }
    vocab
}

fn parse_counts_line(path: &Path, line: &str) -> Result<Vec<u64>> {
    let Some(rest) = line.strip_prefix("Counts") else {
        return Err(InterpolateError::InvalidIntermediate {
            path: path.display().to_string(),
            message: format!("expected Counts line, got {line:?}"),
        });
    };
    rest.split_whitespace()
        .map(|raw| {
            raw.parse::<u64>()
                .map_err(|_| InterpolateError::InvalidIntermediate {
                    path: path.display().to_string(),
                    message: format!("invalid count {raw:?}"),
                })
        })
        .collect()
}

fn parse_intermediate_vocab(path: &Path, bytes: &[u8]) -> Result<Vec<String>> {
    let mut vocab = Vec::new();
    for raw in bytes.split(|byte| *byte == 0) {
        if raw.is_empty() {
            continue;
        }
        let word = std::str::from_utf8(raw)
            .map_err(|_| InterpolateError::InvalidIntermediate {
                path: path.display().to_string(),
                message: "vocab is not valid UTF-8".to_owned(),
            })?
            .to_owned();
        vocab.push(word);
    }
    if vocab.is_empty() {
        return Err(InterpolateError::InvalidIntermediate {
            path: path.display().to_string(),
            message: "empty vocab".to_owned(),
        });
    }
    Ok(vocab)
}

fn intermediate_path(base: &Path, extension: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}.{}", base.display(), extension))
}

fn intermediate_order_path(base: &Path, order: usize) -> std::path::PathBuf {
    std::path::PathBuf::from(format!("{}.{}", base.display(), order))
}

#[cfg(test)]
mod tests;
