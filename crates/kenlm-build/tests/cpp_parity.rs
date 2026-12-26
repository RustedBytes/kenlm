//! Compares estimated models with ARPA files written by C++ `lmplz` for
//! `data/corpus.txt`. The C++ options are listed next to each reference.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use kenlm_build::{
    DiscountConfig, ExternalCountConfig, ExternalEstimateConfig, Smoothing,
    normalize_prune_thresholds, write_arpa_entries_external,
};

const FALLBACK: Smoothing = Smoothing::ModifiedKneserNeyEstimatedWithFallback {
    fallback: DiscountConfig {
        d1: 0.5,
        d2: 1.0,
        d3_plus: 1.5,
    },
};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn config(order: usize) -> ExternalEstimateConfig {
    let mut config = ExternalEstimateConfig::new(
        order,
        ExternalCountConfig::new(std::env::temp_dir().join("kenlm-cpp-parity"), 1000),
    );
    config.smoothing = FALLBACK;
    config
}

/// Maps every n-gram to its probability and backoff, plus the header lines.
fn parse(arpa: &str) -> (Vec<&str>, BTreeMap<&str, (f32, f32)>) {
    let header = arpa
        .lines()
        .filter(|line| line.starts_with("ngram ") && !line.ends_with("=0"))
        .collect();
    let entries = arpa
        .lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let probability = fields.next()?.parse().ok()?;
            let words = fields.next()?;
            let backoff = fields.next().map_or(0.0, |field| field.parse().unwrap());
            Some((words, (probability, backoff)))
        })
        .collect();
    (header, entries)
}

fn assert_matches(config: &ExternalEstimateConfig, reference: &str) {
    let corpus = fs::read(data("corpus.txt")).unwrap();
    let reference = fs::read_to_string(data(reference)).unwrap();
    let (expected_header, expected) = parse(&reference);
    // One byte of memory forces every sort through temporary files.
    for memory in [1, 1 << 20] {
        let mut config = config.clone();
        config.external_count = config.external_count.with_memory_bytes(memory);
        let mut arpa = Vec::new();
        write_arpa_entries_external(Cursor::new(&corpus), config, &mut arpa).unwrap();
        let arpa = String::from_utf8(arpa).unwrap();
        let (header, actual) = parse(&arpa);
        assert_eq!(header, expected_header);
        assert_eq!(
            actual.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>()
        );
        let close = |left: f32, right: f32| left == right || (left - right).abs() < 1e-5;
        for (words, (probability, backoff)) in &expected {
            let actual = actual[words];
            assert!(
                close(actual.0, *probability) && close(actual.1, *backoff),
                "{words:?}: {actual:?} instead of {probability} {backoff}"
            );
        }
    }
}

#[test]
fn estimated_discounts() {
    // -o 2
    let mut config = config(2);
    config.smoothing = Smoothing::ModifiedKneserNeyEstimated;
    assert_matches(&config, "bigram.arpa");
}

#[test]
fn sentences_shorter_than_the_order() {
    // -o 5 --discount_fallback
    assert_matches(&config(5), "short_sentences.arpa");
}

#[test]
fn pruning_moves_mass_to_backoffs() {
    // -o 3 --prune 0 1 --discount_fallback
    let mut config = config(3);
    config.prune_thresholds = Some(normalize_prune_thresholds(3, &[0, 1]).unwrap());
    assert_matches(&config, "pruned.arpa");
}

#[test]
fn pruning_unigrams() {
    // -o 2 --prune 1 --discount_fallback
    let mut config = config(2);
    config.prune_thresholds = Some(normalize_prune_thresholds(2, &[1]).unwrap());
    assert_matches(&config, "pruned_unigrams.arpa");
}

#[test]
fn limited_vocabulary() {
    // -o 2 --limit_vocab_file <(echo a b p q r) --discount_fallback
    let mut config = config(2);
    config.limit_vocab = Some(BTreeSet::from(["a", "b", "p", "q", "r"].map(str::to_owned)));
    assert_matches(&config, "limited_vocab.arpa");
}

#[test]
fn unigram_mass_goes_to_unk_without_interpolation() {
    // -o 1 --interpolate_unigrams 0 --discount_fallback
    let mut config = config(1);
    config.interpolate_unigrams = false;
    assert_matches(&config, "uninterpolated.arpa");
}

#[test]
fn vocabulary_padding_lowers_the_uniform_probability() {
    // -o 1 --vocab_pad 100 --discount_fallback
    let mut config = config(1);
    config.vocab_pad = 100;
    assert_matches(&config, "padded.arpa");
}
