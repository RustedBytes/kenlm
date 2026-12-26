use super::*;

#[test]
fn filters_arpa_entries_by_vocab() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let vocab = parse_vocab("looking on a little more");
    let mut out = Vec::new();
    filter_arpa(&model, &vocab, FilterConfig::default(), &mut out).unwrap();
    let filtered = Model::from_arpa_reader(std::io::BufReader::new(out.as_slice())).unwrap();
    assert!(filtered.vocabulary().contains("looking"));
    assert!(!filtered.vocabulary().contains("biarritz"));
}

#[test]
fn filters_from_vocab_text() {
    let model = Model::load("../../lm/test.arpa").unwrap();
    let mut out = Vec::new();
    filter_arpa_for_vocab_text(&model, "looking on", FilterConfig::default(), &mut out).unwrap();
    let filtered = Model::from_arpa_reader(std::io::BufReader::new(out.as_slice())).unwrap();
    assert!(filtered.vocabulary().contains("looking"));
    assert!(!filtered.vocabulary().contains("little"));
}

#[test]
fn filters_raw_count_lines() {
    let vocab = parse_vocab("looking on");
    let input = "looking on\t7\nlooking little\t3\n<s> looking\t2\n";
    let mut out = Vec::new();
    filter_raw(
        std::io::BufReader::new(input.as_bytes()),
        &vocab,
        false,
        &mut out,
    )
    .unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("looking on\t7"));
    assert!(text.contains("<s> looking\t2"));
    assert!(!text.contains("looking little"));
}

#[test]
fn extracts_phrase_table_vocab() {
    let source = "a b c\nb c\n";
    let table = "a b ||| x y ||| scores\nb c ||| z ||| scores\n";
    let mut out = Vec::new();
    phrase_table_vocab(source, std::io::BufReader::new(table.as_bytes()), &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(lines[0], "x y z");
    assert_eq!(lines[1], "z");
}

#[test]
fn phrase_vocab_matches_clipped_phrase_sequences() {
    let phrases = parse_phrase_vocab("a b\tc\nb c\n");

    assert_eq!(phrases.matching_sentences(&words("a b")), vec![0]);
    assert_eq!(phrases.matching_sentences(&words("b c")), vec![0, 1]);
    assert!(phrases.matching_sentences(&words("a c")).is_empty());
    assert_eq!(
        phrases.matching_sentences(&words("<s> b c </s>")),
        vec![0, 1]
    );
}

#[test]
fn filters_raw_phrase_multiple() {
    let phrases = parse_phrase_vocab("a b\tc\nb c\n");
    let input = "a b\t7\nb c\t5\na c\t3\n";
    let mut outputs = vec![Vec::new(), Vec::new()];

    filter_raw_phrase_multiple(
        std::io::BufReader::new(input.as_bytes()),
        &phrases,
        false,
        &mut outputs,
    )
    .unwrap();

    let first = String::from_utf8(outputs[0].clone()).unwrap();
    let second = String::from_utf8(outputs[1].clone()).unwrap();
    assert!(first.contains("a b\t7"));
    assert!(first.contains("b c\t5"));
    assert!(!first.contains("a c\t3"));
    assert!(!second.contains("a b\t7"));
    assert!(second.contains("b c\t5"));
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(ToOwned::to_owned).collect()
}
