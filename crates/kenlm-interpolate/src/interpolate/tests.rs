use super::*;
use std::io::Cursor;

fn unigram_model(a_log_prob: f32, b_log_prob: f32) -> Model {
    let arpa = format!(
        "\\data\\
ngram 1=5

\\1-grams:
-0.100000 <s>
-0.100000 </s>
{a_log_prob:.6} a
{b_log_prob:.6} b
-3.000000 <unk>

\\end\\
"
    );
    Model::from_arpa_reader(Cursor::new(arpa)).unwrap()
}

#[test]
fn linearly_interpolates_shared_entries() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let out = linear_interpolate(&[model.clone(), model], &[0.25, 0.75]).unwrap();
    let looking = out
        .iter()
        .find(|entry| entry.words == vec!["looking".to_owned()])
        .unwrap();
    assert!((looking.log_prob - -1.285941).abs() < 0.000001);
}

#[test]
fn normalizes_weights_to_sum_to_one() {
    let weights = normalize_weights(&[2.0, 3.0, 5.0]).unwrap();
    assert_eq!(weights, vec![0.2, 0.3, 0.5]);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < f64::EPSILON);
}

#[test]
fn rejects_invalid_weights() {
    assert!(matches!(
        normalize_weights(&[0.5, f64::NAN]),
        Err(InterpolateError::InvalidWeight { index: 1, .. })
    ));
    assert!(matches!(
        normalize_weights(&[0.5, -0.25]),
        Err(InterpolateError::NegativeWeight { index: 1, .. })
    ));
    assert!(matches!(
        normalize_weights(&[0.0, 0.0]),
        Err(InterpolateError::NonPositiveWeightSum)
    ));
}

#[test]
fn linear_interpolate_reuses_normalized_weights() {
    let model = unigram_model(-1.0, -1.0);
    let out = linear_interpolate(&[model.clone(), model], &[2.0, 2.0]).unwrap();
    let a = out
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned()])
        .unwrap();
    assert!((a.log_prob - -1.0).abs() < 0.000001);
}

#[test]
fn tunes_weights_from_heldout_average_probability() {
    let a_model = unigram_model(-0.1, -2.0);
    let b_model = unigram_model(-2.0, -0.1);
    let heldout = ["a a", "a"];

    let weights = tune_weights_from_heldout(&[a_model, b_model], &heldout).unwrap();

    assert_eq!(weights.len(), 2);
    assert!(weights[0] > 0.9, "{weights:?}");
    assert!(weights[1] < 0.1, "{weights:?}");
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000001);
}

#[test]
fn optimizes_heldout_weights_with_em_mixture_likelihood() {
    let a_model = unigram_model(-0.05, -3.0);
    let b_model = unigram_model(-3.0, -0.05);
    let heldout = vec!["a a a a".to_owned(), "b".to_owned()];

    let weights = optimize_weights_from_heldout(
        &[a_model, b_model],
        &heldout,
        OptimizerConfig {
            max_iterations: 200,
            convergence_tolerance: 1.0e-10,
            floor: 1.0e-9,
        },
    )
    .unwrap();

    assert!(weights[0] > 0.70, "{weights:?}");
    assert!(weights[1] < 0.30, "{weights:?}");
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000001);
}

#[test]
fn reads_cpp_little_endian_intermediate_fixture() {
    let model = read_intermediate("../../lm/common/test_data/littleendian/toy0").unwrap();

    assert_eq!(model.order, 3);
    assert_eq!(model.counts, vec![5, 7, 7]);
    let unigram = model
        .entries
        .iter()
        .find(|entry| entry.words == vec!["a".to_owned()])
        .unwrap();
    assert!((unigram.log_prob - -0.46943438).abs() < 0.000001);
    assert!((unigram.backoff.unwrap() - -std::f32::consts::LOG10_2).abs() < 0.000001);
    let trigram = model
        .entries
        .iter()
        .find(|entry| entry.words == vec!["<s>".to_owned(), "a".to_owned(), "a".to_owned()])
        .unwrap();
    assert!((trigram.log_prob - -0.14885087).abs() < 0.000001);
    assert_eq!(trigram.backoff, None);
}

#[test]
fn writes_and_reads_intermediate_round_trip() {
    let dir = std::env::temp_dir().join(format!("kenlm-rust-intermediate-{}", std::process::id()));
    let base = dir.join("model");
    std::fs::create_dir_all(&dir).unwrap();
    let entries = vec![
        NGramEntry {
            words: vec!["<s>".to_owned()],
            log_prob: 0.0,
            backoff: Some(-0.1),
        },
        NGramEntry {
            words: vec!["a".to_owned()],
            log_prob: -0.2,
            backoff: Some(-0.3),
        },
        NGramEntry {
            words: vec!["<s>".to_owned(), "a".to_owned()],
            log_prob: -0.4,
            backoff: None,
        },
    ];

    write_intermediate(&base, 2, &entries).unwrap();
    let model = read_intermediate(&base).unwrap();

    assert_eq!(model.order, 2);
    assert_eq!(model.counts, vec![2, 1]);
    assert_eq!(model.entries.len(), 3);
    assert!(
        model
            .entries
            .iter()
            .any(|entry| entry.words == vec!["<s>".to_owned(), "a".to_owned()])
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn tunes_weights_from_intermediate_heldout() {
    let dir = std::env::temp_dir().join(format!(
        "kenlm-rust-intermediate-tune-{}",
        std::process::id()
    ));
    let left = dir.join("left");
    let right = dir.join("right");
    std::fs::create_dir_all(&dir).unwrap();
    let left_entries = unigram_model(-0.1, -2.0).ngrams().unwrap();
    let right_entries = unigram_model(-2.0, -0.1).ngrams().unwrap();
    write_intermediate(&left, 1, &left_entries).unwrap();
    write_intermediate(&right, 1, &right_entries).unwrap();

    let heldout = ["a a", "a"];
    let weights = tune_weights_from_intermediate_heldout(&[&left, &right], &heldout).unwrap();

    assert_eq!(weights.len(), 2);
    assert!(weights[0] > 0.9, "{weights:?}");
    assert!(weights[1] < 0.1, "{weights:?}");
    let _ = std::fs::remove_dir_all(dir);
}
