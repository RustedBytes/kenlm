use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::Path;

use crate::estimate::arpa::{
    add_k_arpa_entries, arpa_entries, entries_from_counts, estimate_arpa_entries_external,
    mle_arpa_entries, modified_kneser_ney_estimated_arpa_entries,
};
use crate::estimate::chunk::{cleanup_spilled_count_paths, write_count_chunk};
use crate::estimate::config::{
    CountOptions, ExternalCountConfig, ExternalEstimateConfig, Smoothing, SpecialSymbolHandling,
};
use crate::estimate::count::{
    CountMap, count_ngrams, count_ngrams_with_options, limit_counts_to_vocab,
};
use crate::estimate::discount::{CountsOfCounts, DiscountConfig, chen_goodman_discount};
use crate::estimate::error::{BuildError, CountError};
use crate::estimate::external::{
    count_ngrams_external_with_options, for_each_external_count_record,
};
use crate::estimate::kneser_ney::{DiscountPolicy, KneserNeyConfig};
use crate::estimate::merge::{PARALLEL_MERGE_FAN_IN, merge_count_chunks_with};
use crate::estimate::prune::{normalize_prune_thresholds, prune_counts};
use crate::estimate::tokenize::{ASCII_TOKEN_SCAN_LANES, BOS, EOS, sentence_tokens};

#[test]
fn counts_sentence_ngrams_with_boundaries() {
    let counts = count_ngrams(Cursor::new("a b\na b\n"), 2).unwrap();
    assert_eq!(counts[&vec!["a".to_owned()]], 2);
    assert_eq!(counts[&vec!["<s>".to_owned(), "a".to_owned()]], 2);
    assert_eq!(counts[&vec!["b".to_owned(), "</s>".to_owned()]], 2);
}

#[test]
fn chunked_ascii_tokenizer_matches_ascii_whitespace_boundaries() {
    let tokens = sentence_tokens(
        " alpha\tbeta\ngamma\rdelta\x0bepsilon\x0czeta ",
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
        1,
    )
    .unwrap();

    assert_eq!(
        tokens,
        vec![
            "<s>".to_owned(),
            "alpha".to_owned(),
            "beta".to_owned(),
            "gamma".to_owned(),
            "delta".to_owned(),
            "epsilon".to_owned(),
            "zeta".to_owned(),
            "</s>".to_owned(),
        ]
    );
}

#[test]
fn chunked_ascii_tokenizer_handles_tokens_around_chunk_boundaries() {
    let options = CountOptions {
        special_symbols: SpecialSymbolHandling::Reject,
    };
    for first_len in 1..=3 * ASCII_TOKEN_SCAN_LANES {
        for second_len in [1, ASCII_TOKEN_SCAN_LANES - 1, ASCII_TOKEN_SCAN_LANES] {
            let first = "a".repeat(first_len);
            let second = "b".repeat(second_len);
            let tokens = sentence_tokens(&format!("{first} {second}"), options, 1).unwrap();
            assert_eq!(tokens, ["<s>", &first, &second, "</s>"]);
        }
    }
}

#[test]
fn ascii_tokenizer_separators_do_not_depend_on_position() {
    let options = CountOptions {
        special_symbols: SpecialSymbolHandling::Reject,
    };
    for separator in [' ', '\t', '\n', '\x0b', '\x0c', '\r'] {
        for first_len in 1..=2 * ASCII_TOKEN_SCAN_LANES {
            let first = "a".repeat(first_len);
            let tokens = sentence_tokens(&format!("{first}{separator}b"), options, 1).unwrap();
            assert_eq!(tokens, ["<s>", &first, "b", "</s>"]);
        }
    }
}

#[test]
fn tokenizer_keeps_unicode_spaces_inside_tokens() {
    let tokens = sentence_tokens(
        "alpha\u{2003}beta",
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
        1,
    )
    .unwrap();

    assert_eq!(
        tokens,
        vec![
            "<s>".to_owned(),
            "alpha\u{2003}beta".to_owned(),
            "</s>".to_owned(),
        ]
    );
}

#[test]
fn default_count_options_reject_special_symbols() {
    let error = count_ngrams_with_options(Cursor::new("a <s> b\n"), 2, CountOptions::default())
        .unwrap_err();

    match error {
        CountError::SpecialSymbol { line, symbol } => {
            assert_eq!(line, 1);
            assert_eq!(symbol, "<s>");
        }
        CountError::Io(error) => panic!("unexpected io error: {error}"),
        CountError::Interrupted => panic!("unexpected interruption"),
    }
}

#[test]
fn skip_symbols_counts_surrounding_words_with_boundaries() {
    let counts = count_ngrams_with_options(
        Cursor::new("alpha <s> beta </s> gamma <unk>\n"),
        2,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Skip,
        },
    )
    .unwrap();

    assert_eq!(counts[&vec!["<s>".to_owned(), "alpha".to_owned()]], 1);
    assert_eq!(counts[&vec!["alpha".to_owned(), "beta".to_owned()]], 1);
    assert_eq!(counts[&vec!["beta".to_owned(), "gamma".to_owned()]], 1);
    assert_eq!(counts[&vec!["gamma".to_owned(), "</s>".to_owned()]], 1);
    assert!(!counts.contains_key(&vec!["<unk>".to_owned()]));
}

#[test]
fn external_counting_matches_in_memory_counting_across_spills() {
    let corpus = "a b\na b\na c\n";
    let temp_prefix =
        std::env::temp_dir().join(format!("kenlm-rust-external-counts-{}", std::process::id()));
    let config = ExternalCountConfig::new(&temp_prefix, 2);

    let expected = count_ngrams_with_options(
        Cursor::new(corpus),
        3,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
    )
    .unwrap();
    let actual = count_ngrams_external_with_options(
        Cursor::new(corpus),
        3,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
        &config,
    )
    .unwrap();

    assert_eq!(actual, expected);
}

#[test]
fn external_counting_merges_sorted_runs_by_ngram() {
    let corpus = "b a\na b\nb a\na b\n";
    let temp_prefix = std::env::temp_dir().join(format!(
        "kenlm-rust-external-counts-merge-{}",
        std::process::id()
    ));
    let config = ExternalCountConfig::new(&temp_prefix, 1);

    let counts = count_ngrams_external_with_options(
        Cursor::new(corpus),
        2,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
        &config,
    )
    .unwrap();

    assert_eq!(counts[&vec!["a".to_owned(), "b".to_owned()]], 2);
    assert_eq!(counts[&vec!["b".to_owned(), "a".to_owned()]], 2);
}

#[test]
fn external_count_records_can_be_consumed_as_sorted_stream() {
    let temp_prefix = std::env::temp_dir().join(format!(
        "kenlm-rust-external-counts-stream-{}",
        std::process::id()
    ));
    let config = ExternalCountConfig::new(&temp_prefix, 1);
    let mut records = Vec::new();

    for_each_external_count_record(
        Cursor::new("b a\na b\n"),
        2,
        CountOptions::default(),
        &config,
        |ngram, count| records.push((ngram.to_vec(), count)),
    )
    .unwrap();

    assert!(records.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    assert!(records.contains(&(vec!["a".to_owned(), "b".to_owned()], 1)));
    assert!(records.contains(&(vec!["b".to_owned(), "a".to_owned()], 1)));
}

#[test]
fn parallel_external_count_merge_preserves_sorted_totals_and_cleans_intermediates() {
    let temp_dir = std::env::temp_dir().join(format!(
        "kenlm-rust-external-counts-parallel-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    let temp_prefix = temp_dir.join("counts");
    let paths = (0..(PARALLEL_MERGE_FAN_IN + 8))
        .map(|index| {
            let path = temp_dir.join(format!("input-{index}"));
            let ngrams = vec![
                vec!["alpha".to_owned()],
                vec!["shared".to_owned()],
                vec!["zulu".to_owned(), index.to_string()],
            ];
            write_count_chunk(&path, &ngrams).unwrap();
            path
        })
        .collect::<Vec<_>>();

    let mut records = Vec::new();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            merge_count_chunks_with(&paths, &temp_prefix, 4, |ngram, count| {
                records.push((ngram.to_vec(), count));
            })
        })
        .unwrap();

    assert!(records.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    assert_eq!(
        records
            .iter()
            .find(|(ngram, _count)| ngram == &vec!["alpha".to_owned()])
            .map(|(_ngram, count)| *count),
        Some((PARALLEL_MERGE_FAN_IN + 8) as u64)
    );
    assert_eq!(
        records
            .iter()
            .find(|(ngram, _count)| ngram == &vec!["shared".to_owned()])
            .map(|(_ngram, count)| *count),
        Some((PARALLEL_MERGE_FAN_IN + 8) as u64)
    );
    cleanup_spilled_count_paths(&paths);
    assert_no_count_chunks(&temp_dir);
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn external_counting_rejects_special_symbols() {
    let temp_prefix = std::env::temp_dir().join(format!(
        "kenlm-rust-external-counts-symbols-{}",
        std::process::id()
    ));
    let config = ExternalCountConfig::new(&temp_prefix, 2);
    let error = count_ngrams_external_with_options(
        Cursor::new("a <unk>\n"),
        2,
        CountOptions::default(),
        &config,
    )
    .unwrap_err();

    match error {
        CountError::SpecialSymbol { line, symbol } => {
            assert_eq!(line, 1);
            assert_eq!(symbol, "<unk>");
        }
        CountError::Io(error) => panic!("unexpected io error: {error}"),
        CountError::Interrupted => panic!("unexpected interruption"),
    }
}

#[test]
fn external_counting_cleans_spilled_chunks_on_error() {
    let temp_dir = std::env::temp_dir().join(format!(
        "kenlm-rust-external-counts-cleanup-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();
    let temp_prefix = temp_dir.join("counts");
    let config = ExternalCountConfig::new(&temp_prefix, 1);

    let error = count_ngrams_external_with_options(
        Cursor::new("a b\na <unk>\n"),
        2,
        CountOptions::default(),
        &config,
    )
    .unwrap_err();

    match error {
        CountError::SpecialSymbol { line, symbol } => {
            assert_eq!(line, 2);
            assert_eq!(symbol, "<unk>");
        }
        CountError::Io(error) => panic!("unexpected io error: {error}"),
        CountError::Interrupted => panic!("unexpected interruption"),
    }
    assert_no_count_chunks(&temp_dir);
    let _ = fs::remove_dir_all(&temp_dir);
}

fn assert_no_count_chunks(temp_dir: &Path) {
    let leftovers = fs::read_dir(temp_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    assert!(leftovers.is_empty(), "leftover count chunks: {leftovers:?}");
}

#[test]
fn legacy_count_ngrams_allows_corpus_special_symbols() {
    let counts = count_ngrams(Cursor::new("a <s> b\n"), 2).unwrap();
    assert_eq!(counts[&vec!["<s>".to_owned()]], 2);
    assert_eq!(counts[&vec!["a".to_owned(), "<s>".to_owned()]], 1);
    assert_eq!(counts[&vec!["<s>".to_owned(), "b".to_owned()]], 1);
}

#[test]
fn normalizes_prune_thresholds_with_padding() {
    assert_eq!(normalize_prune_thresholds(1, &[]).unwrap(), vec![0]);
    assert_eq!(
        normalize_prune_thresholds(4, &[0, 2]).unwrap(),
        vec![0, 2, 2, 2]
    );
}

#[test]
fn rejects_invalid_prune_thresholds() {
    assert_eq!(
        normalize_prune_thresholds(0, &[]),
        Err(BuildError::InvalidPruneThreshold { order: 0 })
    );
    assert_eq!(
        normalize_prune_thresholds(2, &[0, 1, 2]),
        Err(BuildError::TooManyPruneThresholds {
            order: 2,
            provided: 3
        })
    );
    assert_eq!(
        normalize_prune_thresholds(3, &[0, 2, 1]),
        Err(BuildError::DecreasingPruneThreshold {
            previous_order: 2,
            previous: 2,
            order: 3,
            threshold: 1
        })
    );
}

#[test]
fn prunes_counts_above_unigram_order_by_threshold() {
    let counts = CountMap::from([
        (vec![BOS.to_owned()], 1),
        (vec![EOS.to_owned()], 1),
        (vec!["a".to_owned()], 1),
        (vec!["b".to_owned()], 2),
        (vec![BOS.to_owned(), "a".to_owned()], 1),
        (vec!["a".to_owned(), "b".to_owned()], 2),
        (vec!["b".to_owned(), EOS.to_owned()], 3),
        (vec!["a".to_owned(), "b".to_owned(), EOS.to_owned()], 2),
        (vec![BOS.to_owned(), "a".to_owned(), "b".to_owned()], 3),
    ]);

    let pruned = prune_counts(&counts, &[5, 1, 2]);

    assert!(pruned.contains_key(&vec![BOS.to_owned()]));
    assert!(pruned.contains_key(&vec![EOS.to_owned()]));
    assert!(pruned.contains_key(&vec!["a".to_owned()]));
    assert!(pruned.contains_key(&vec!["b".to_owned()]));
    assert!(!pruned.contains_key(&vec![BOS.to_owned(), "a".to_owned()]));
    assert!(pruned.contains_key(&vec!["a".to_owned(), "b".to_owned()]));
    assert!(pruned.contains_key(&vec!["b".to_owned(), EOS.to_owned()]));
    assert!(!pruned.contains_key(&vec!["a".to_owned(), "b".to_owned(), EOS.to_owned()]));
    assert!(pruned.contains_key(&vec![BOS.to_owned(), "a".to_owned(), "b".to_owned()]));
}

#[test]
fn limit_counts_to_vocab_keeps_only_vocab_ngrams_and_boundaries() {
    let counts = count_ngrams(Cursor::new("a b\na c\n"), 2).unwrap();
    let vocab = BTreeSet::from(["a".to_owned(), "b".to_owned()]);

    let limited = limit_counts_to_vocab(&counts, &vocab);

    assert!(limited.contains_key(&vec![BOS.to_owned()]));
    assert!(limited.contains_key(&vec![EOS.to_owned()]));
    assert!(limited.contains_key(&vec!["a".to_owned()]));
    assert!(limited.contains_key(&vec!["b".to_owned()]));
    assert!(limited.contains_key(&vec!["a".to_owned(), "b".to_owned()]));
    assert!(!limited.contains_key(&vec!["c".to_owned()]));
    assert!(!limited.contains_key(&vec!["a".to_owned(), "c".to_owned()]));
}

#[test]
fn external_estimation_pipeline_matches_manual_count_path() {
    let corpus = "a b\na c\n";
    let temp_prefix = std::env::temp_dir().join(format!(
        "kenlm-rust-external-estimate-{}",
        std::process::id()
    ));
    let config = ExternalEstimateConfig {
        order: 2,
        count_options: CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
        external_count: ExternalCountConfig::new(&temp_prefix, 2),
        smoothing: Smoothing::AddK { k: 0.5 },
        prune_thresholds: None,
        limit_vocab: None,
        interpolate_unigrams: true,
        vocab_pad: 0,
    };

    let expected_counts = count_ngrams_with_options(
        Cursor::new(corpus),
        2,
        CountOptions {
            special_symbols: SpecialSymbolHandling::Reject,
        },
    )
    .unwrap();
    let expected = arpa_entries(&expected_counts, Smoothing::AddK { k: 0.5 }).unwrap();
    let actual = estimate_arpa_entries_external(Cursor::new(corpus), config).unwrap();

    assert_eq!(actual, expected);
}

#[test]
fn creates_mle_arpa_entries() {
    let counts = count_ngrams(Cursor::new("a b\na c\n"), 2).unwrap();
    let entries = mle_arpa_entries(&counts);
    let a_b = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned()])
        .unwrap();
    assert!((a_b.log_prob - (0.5_f32).log10()).abs() < 0.000001);
}

#[test]
fn creates_add_k_arpa_entries() {
    let counts = count_ngrams(Cursor::new("a b\na c\n"), 2).unwrap();
    let entries = add_k_arpa_entries(&counts, 1.0).unwrap();
    let a_b = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned()])
        .unwrap();

    assert!((a_b.log_prob - (2.0_f32 / 7.0).log10()).abs() < 0.000001);
}

#[test]
fn add_k_smooths_unigrams() {
    let counts = count_ngrams(Cursor::new("a b\na c\n"), 2).unwrap();
    let entries = add_k_arpa_entries(&counts, 0.5).unwrap();
    let b = entries
        .iter()
        .find(|entry| entry.words == vec!["b".to_owned()])
        .unwrap();

    assert!((b.log_prob - (1.5_f32 / 10.5).log10()).abs() < 0.000001);
}

#[test]
fn rejects_invalid_add_k_values() {
    let counts = count_ngrams(Cursor::new("a b\n"), 2).unwrap();

    assert_eq!(
        add_k_arpa_entries(&counts, 0.0),
        Err(BuildError::InvalidAddK { k: 0.0 })
    );
    assert_eq!(
        add_k_arpa_entries(&counts, f64::INFINITY),
        Err(BuildError::InvalidAddK { k: f64::INFINITY })
    );
}

#[test]
fn creates_modified_kneser_ney_bigram_entries() {
    let counts = count_ngrams(Cursor::new("a b\na c\nd b\n"), 2).unwrap();
    let entries = arpa_entries(
        &counts,
        Smoothing::ModifiedKneserNey {
            discount: DiscountConfig {
                d1: 0.5,
                d2: 1.0,
                d3_plus: 1.5,
            },
        },
    )
    .unwrap();

    let a_b = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned()])
        .unwrap();
    let a_c = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "c".to_owned()])
        .unwrap();
    let a = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned()])
        .unwrap();

    assert!((a_b.log_prob - (61.0_f32 / 168.0).log10()).abs() < 0.000001);
    assert!((a_c.log_prob - (55.0_f32 / 168.0).log10()).abs() < 0.000001);
    assert!((a.backoff.unwrap() - 0.5_f32.log10()).abs() < 0.000001);
}

#[test]
fn creates_modified_kneser_ney_trigram_entries() {
    let counts = count_ngrams(Cursor::new("a b c\na b d\nx b c\n"), 3).unwrap();
    let entries = arpa_entries(
        &counts,
        Smoothing::ModifiedKneserNey {
            discount: DiscountConfig {
                d1: 0.5,
                d2: 1.0,
                d3_plus: 1.5,
            },
        },
    )
    .unwrap();

    let a_b_c = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned(), "c".to_owned()])
        .unwrap();
    let b_c = entries
        .iter()
        .find(|entry| entry.words == vec!["b".to_owned(), "c".to_owned()])
        .unwrap();

    assert!((a_b_c.log_prob - (605.0_f32 / 1344.0).log10()).abs() < 0.000001);
    assert!((b_c.backoff.unwrap() - 0.5_f32.log10()).abs() < 0.000001);
}

fn counts_of_counts(counts: &[u64]) -> CountsOfCounts {
    let mut result = CountsOfCounts::default();
    for count in counts {
        result.add(*count);
    }
    result
}

#[test]
fn estimates_chen_goodman_discount_formula() {
    let discount = chen_goodman_discount(counts_of_counts(&[1, 1, 1, 1, 2, 2, 3, 4]), 2).unwrap();

    assert!((discount.d1 - 0.5).abs() < 0.000001);
    assert!((discount.d2 - 1.25).abs() < 0.000001);
    assert!((discount.d3_plus - 1.0).abs() < 0.000001);
}

#[test]
fn rejects_unavailable_chen_goodman_discount_estimates() {
    assert_eq!(
        chen_goodman_discount(counts_of_counts(&[1, 2]), 2),
        Err(BuildError::DiscountEstimationUnavailable { order: 2 })
    );
}

#[test]
fn order_specific_mkn_discounts_drive_probabilities_and_backoff() {
    let counts = count_ngrams(Cursor::new("a b c\na b d\nx b c\n"), 3).unwrap();
    let entries = entries_from_counts(
        &counts,
        &KneserNeyConfig {
            discounts: DiscountPolicy::Fixed(vec![
                DiscountConfig {
                    d1: 0.0,
                    d2: 0.0,
                    d3_plus: 0.0,
                },
                DiscountConfig {
                    d1: 0.5,
                    d2: 1.0,
                    d3_plus: 1.5,
                },
                DiscountConfig {
                    d1: 0.25,
                    d2: 0.5,
                    d3_plus: 0.75,
                },
            ]),
            prune_thresholds: &[],
            limit_vocab: None,
            interpolate_unigrams: true,
            vocab_pad: 0,
        },
    )
    .unwrap();

    let a_b_c = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned(), "c".to_owned()])
        .unwrap();
    let b_c = entries
        .iter()
        .find(|entry| entry.words == vec!["b".to_owned(), "c".to_owned()])
        .unwrap();

    assert!((a_b_c.log_prob - (91.0_f32 / 192.0).log10()).abs() < 0.000001);
    assert!((b_c.backoff.unwrap() - 0.25_f32.log10()).abs() < 0.000001);
}

#[test]
fn estimated_discounts_need_every_count_of_counts() {
    // C++ lmplz rejects this corpus as well: all unigrams have one context.
    let corpus = "a b\na b\nc d\nc d\nc d\ne f\n";
    let counts = count_ngrams(Cursor::new(corpus), 2).unwrap();
    assert_eq!(
        modified_kneser_ney_estimated_arpa_entries(&counts),
        Err(BuildError::DiscountEstimationUnavailable { order: 1 })
    );
}

#[test]
fn estimated_modified_kneser_ney_uses_fallback_when_counts_are_sparse() {
    let counts = count_ngrams(Cursor::new("a b\n"), 2).unwrap();
    let entries = arpa_entries(
        &counts,
        Smoothing::ModifiedKneserNeyEstimatedWithFallback {
            fallback: DiscountConfig {
                d1: 0.5,
                d2: 1.0,
                d3_plus: 1.5,
            },
        },
    )
    .unwrap();

    let a_b = entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned(), "b".to_owned()])
        .unwrap();
    assert!(a_b.log_prob.is_finite());
}
