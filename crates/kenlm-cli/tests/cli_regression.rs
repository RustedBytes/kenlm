use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before UNIX epoch")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("kenlm-cli-{name}-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).expect("failed to create temporary directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(path)
}

fn run_with_stdin(bin: &str, args: &[&str], stdin: &str) -> std::process::Output {
    let mut child = Command::new(bin)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn command");
    if let Err(err) = child
        .stdin
        .as_mut()
        .expect("failed to open stdin")
        .write_all(stdin.as_bytes())
    {
        assert_eq!(
            err.kind(),
            io::ErrorKind::BrokenPipe,
            "failed to write stdin: {err}"
        );
    }
    child.wait_with_output().expect("failed to wait on command")
}

fn stdout(output: &std::process::Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout was not UTF-8")
}

fn stderr(output: &std::process::Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr was not UTF-8")
}

fn assert_success(output: &std::process::Output) {
    assert!(
        output.status.success(),
        "command failed with status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout(output),
        stderr(output)
    );
}

fn write_jsonl_text_dir(temp: &TempDir, name: &str, rows: &[&str]) -> PathBuf {
    let input = temp.path().join(name);
    fs::create_dir(&input).expect("failed to create input directory");
    let mut jsonl = String::new();
    for row in rows {
        jsonl.push_str("{\"text\":\"");
        jsonl.push_str(row);
        jsonl.push_str("\"}\n");
    }
    fs::write(input.join("part.jsonl"), jsonl).expect("failed to write JSONL fixture");
    input
}

/// Writes two rows with a text column and an unrelated number column.
fn write_parquet(path: &Path, texts: [&str; 2]) {
    use parquet::data_type::{ByteArray, ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let schema = "message rows { required int64 other; optional binary text (UTF8); }";
    let schema = parse_message_type(schema).expect("failed to parse parquet schema");
    let file = fs::File::create(path).expect("failed to create parquet fixture");
    let mut writer = SerializedFileWriter::new(file, schema.into(), Default::default())
        .expect("failed to start parquet fixture");
    let mut rows = writer.next_row_group().expect("failed to add rows");
    let mut column = rows.next_column().unwrap().unwrap();
    column
        .typed::<Int64Type>()
        .write_batch(&[1, 2], None, None)
        .expect("failed to write numbers");
    column.close().unwrap();
    let mut column = rows.next_column().unwrap().unwrap();
    column
        .typed::<ByteArrayType>()
        .write_batch(&texts.map(ByteArray::from), Some(&[1, 1]), None)
        .expect("failed to write texts");
    column.close().unwrap();
    rows.close().unwrap();
    writer.close().expect("failed to finish parquet fixture");
}

#[test]
fn query_scores_sentences_and_prints_summary() {
    let model = fixture("lm/test.arpa");
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", model.to_str().unwrap()],
        "looking on\n",
    );

    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("Summary: sentences=1 tokens=3"));
    assert!(text.contains("oov=0"));
    assert!(text.contains("perplexity="));
}

#[test]
fn lmplz_accepts_options_after_discount_fallback() {
    let lmplz = env!("CARGO_BIN_EXE_lmplz");
    let corpus = "a small corpus\na small test\n";
    let expected = run_with_stdin(lmplz, &["-o", "2", "--discount_fallback"], corpus);
    assert_success(&expected);
    for values in [&[][..], &["0.5", "1", "1.5"]] {
        let mut arguments = vec!["-o", "2", "--discount_fallback"];
        arguments.extend(values);
        arguments.extend(["-S", "50M"]);
        let output = run_with_stdin(lmplz, &arguments, corpus);
        assert_success(&output);
        assert_eq!(output.stdout, expected.stdout);
    }

    let output = run_with_stdin(lmplz, &["-o", "2", "--discount_fallback", "-1"], corpus);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("D1 must be"));
}

#[test]
fn query_output_does_not_depend_on_threads() {
    let query = env!("CARGO_BIN_EXE_query");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../lm/test.arpa");
    let corpus = (0..3000)
        .map(|line| ["looking on a little", "more unknown", "", "a\r"][line % 4].to_owned() + "\n")
        .collect::<String>()
        + "looking";
    let run = |threads| run_with_stdin(query, &["--threads", threads, model], &corpus);
    let expected = run("1");
    assert_success(&expected);
    let text = String::from_utf8_lossy(&expected.stdout);
    assert!(text.contains("Summary: sentences=3001 "));
    assert_eq!(run("4").stdout, expected.stdout);

    let output = run("0");
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("must be a positive integer"));
}

#[test]
fn query_answers_before_the_input_ends() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_query"))
        .args(["-v", "sentence"])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/../../lm/test.arpa"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = std::io::BufReader::new(child.stdout.take().unwrap());
    for _ in 0..2 {
        stdin.write_all(b"looking on\n").unwrap();
        let mut answer = String::new();
        std::io::BufRead::read_line(&mut stdout, &mut answer).unwrap();
        assert!(answer.starts_with("Total: "), "{answer}");
    }
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn query_totals_stay_exact_for_long_corpora() {
    let query = env!("CARGO_BIN_EXE_query");
    let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../lm/test.arpa");
    let total = |sentences: usize| {
        let corpus = "looking on a little more\n".repeat(sentences);
        let output = run_with_stdin(query, &["-v", "summary", model], &corpus);
        assert_success(&output);
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        let (_, total) = text.split_once("total_log10=").unwrap();
        total.split(' ').next().unwrap().parse::<f64>().unwrap()
    };
    let expected = total(1) * 50_000.0;
    assert!((total(50_000) - expected).abs() < 0.01);
}

#[test]
fn query_applies_the_load_mode() {
    let temp = TempDir::new("query-load-mode");
    let binary = temp.path().join("model.bin");
    let output = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("probing")
        .arg(fixture("lm/test.arpa"))
        .arg(&binary)
        .output()
        .expect("failed to run build_binary");
    assert_success(&output);
    let binary = binary.to_str().unwrap();

    let query = |arguments: &[&str]| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_query"))
            .args(arguments)
            .env("RUST_LOG", "info")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to start query");
        // Query may exit before reading when the arguments are invalid.
        let _ = child.stdin.take().unwrap().write_all(b"looking on\n");
        child.wait_with_output().expect("failed to run query")
    };
    let expected = query(&[binary]);
    assert_success(&expected);
    for (mode, method) in [
        ("lazy", "Lazy"),
        ("populate", "PopulateOrRead"),
        ("read", "Read"),
        ("parallel", "ParallelRead"),
    ] {
        let output = query(&["-l", mode, binary]);
        assert_success(&output);
        assert_eq!(output.stdout, expected.stdout);
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(log.contains(&format!("load_method={method} ")), "{log}");
    }

    let output = query(&["-l", "wrong", binary]);
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("possible values: lazy, populate, read, parallel")
    );
}

#[test]
fn query_reads_jsonl_text_directory() {
    let temp = TempDir::new("query-jsonl-dir");
    let input = write_jsonl_text_dir(&temp, "input", &["looking on", "a little"]);
    let model = fixture("lm/test.arpa");

    let output = Command::new(env!("CARGO_BIN_EXE_query"))
        .arg("-v")
        .arg("summary")
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .arg(&model)
        .output()
        .expect("failed to run query");

    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("Summary: sentences=2"), "{text}");
}

#[test]
fn lmplz_emits_add_k_smoothed_arpa() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--add-k", "0.5"],
        "a b\na c\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"));
    assert!(arpa.contains("ngram 1=5"));
    assert!(arpa.contains("ngram 2=5"));
    assert!(arpa.contains("-0.47712126\ta b"));
}

#[test]
fn lmplz_uses_external_count_options() {
    let temp = TempDir::new("lmplz-external-counts");
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "-T",
            temp.path().join("counts").to_str().unwrap(),
            "--sort_block",
            "128b",
        ],
        "a b\na b\na c\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(arpa.contains("a c"), "{arpa}");
}

#[test]
fn lmplz_filters_text_with_piccolo_lua() {
    let temp = TempDir::new("lmplz-lua-filter");
    let script = temp.path().join("filter.lua");
    fs::write(
        &script,
        r"
return function(text)
  text = kenlm.lower(text)
  text = kenlm.remove_punctuation(text)
  return kenlm.collapse_whitespace(text)
end
",
    )
    .expect("failed to write Lua filter");

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--text_filter",
            script.to_str().unwrap(),
        ],
        "Hello, WORLD!\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("hello world"), "{arpa}");
    assert!(!arpa.contains("Hello"), "{arpa}");
    assert!(!arpa.contains("WORLD"), "{arpa}");
}

#[test]
fn lmplz_accepts_configurable_threads() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--threads", "2", "--add-k", "0.5"],
        "a b\na c\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_rejects_invalid_thread_count() {
    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("2")
        .arg("--threads")
        .arg("0")
        .output()
        .expect("failed to run lmplz");

    assert!(!output.status.success());
    assert!(stderr(&output).contains("'--threads <N>': must be a positive integer"));
}

#[test]
fn lmplz_accepts_cpp_pipeline_compatibility_options() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--interpolate_unigrams",
            "1",
            "--minimum_block",
            "8K",
            "--block_count",
            "2",
            "--vocab_estimate",
            "16",
            "--vocab_pad",
            "3",
            "--renumber",
            "--collapse_values",
        ],
        "a b\na c\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_limits_counts_to_vocab_file() {
    let temp = TempDir::new("lmplz-limit-vocab");
    let vocab = temp.path().join("vocab.txt");
    fs::write(&vocab, "a\nb\n").expect("failed to write vocab fixture");

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--limit_vocab_file",
            vocab.to_str().unwrap(),
        ],
        "a b\na c\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(!arpa.contains("\tc"), "{arpa}");
    assert!(!arpa.contains("a c"), "{arpa}");
}

#[test]
fn lmplz_verbose_header_precedes_arpa_data() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--add-k", "0.5", "--verbose_header"],
        "a b\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.starts_with("# Rust KenLM lmplz\n# order: 2\n"));
    assert!(arpa.contains("\\data\\"));
}

#[test]
fn lmplz_reads_text_file_and_writes_arpa_file() {
    let temp = TempDir::new("lmplz-path-io");
    let text = temp.path().join("corpus.txt");
    let arpa_path = temp.path().join("model.arpa");
    fs::write(&text, "a b\na c\n").expect("failed to write corpus fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("2")
        .arg("--mkn")
        .arg("--text")
        .arg(&text)
        .arg("--arpa")
        .arg(&arpa_path)
        .output()
        .expect("failed to run lmplz");

    assert_success(&output);
    assert_eq!(stdout(&output), "");
    let arpa = fs::read_to_string(&arpa_path).expect("missing ARPA output");
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("ngram 1=6"), "{arpa}");
    assert!(arpa.contains("ngram 2=5"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_reads_jsonl_text_directory() {
    let temp = TempDir::new("lmplz-jsonl-dir");
    let input = temp.path().join("input");
    fs::create_dir(&input).expect("failed to create input directory");
    fs::write(
        input.join("part-2.jsonl"),
        "{\"text\":\"b c\"}\n{\"text\":null}\n",
    )
    .expect("failed to write JSONL fixture");
    fs::write(input.join("part-1.jsonl"), "{\"text\":\"a b\"}\n")
        .expect("failed to write JSONL fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("2")
        .arg("--mkn")
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .output()
        .expect("failed to run lmplz");

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(arpa.contains("b c"), "{arpa}");
}

#[test]
fn lmplz_reads_parquet_text_directory() {
    let temp = TempDir::new("lmplz-parquet-dir");
    let input = temp.path().join("input");
    fs::create_dir(&input).expect("failed to create input directory");
    write_parquet(&input.join("part.parquet"), ["a b", "a c"]);

    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("2")
        .arg("--mkn")
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .output()
        .expect("failed to run lmplz");

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(arpa.contains("a c"), "{arpa}");
}

#[test]
fn count_ngrams_reads_jsonl_text_directory() {
    let temp = TempDir::new("count-ngrams-jsonl-dir");
    let input = temp.path().join("input");
    fs::create_dir(&input).expect("failed to create input directory");
    fs::write(
        input.join("part-2.jsonl"),
        "{\"text\":\"b c\"}\n{\"text\":null}\n",
    )
    .expect("failed to write JSONL fixture");
    fs::write(input.join("part-1.ndjson"), "{\"text\":\"a b\"}\n")
        .expect("failed to write JSONL fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_count_ngrams"))
        .arg("-o")
        .arg("1")
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .output()
        .expect("failed to run count_ngrams");

    assert_success(&output);
    let counts = stdout(&output);
    assert!(counts.contains("1\ta\n"), "{counts}");
    assert!(counts.contains("2\tb\n"), "{counts}");
    assert!(counts.contains("1\tc\n"), "{counts}");
}

#[test]
fn count_ngrams_reads_parquet_text_directory() {
    let temp = TempDir::new("count-ngrams-parquet-dir");
    let input = temp.path().join("input");
    fs::create_dir(&input).expect("failed to create input directory");
    write_parquet(&input.join("part.parquet"), ["a b", "a c"]);

    let output = Command::new(env!("CARGO_BIN_EXE_count_ngrams"))
        .arg("-o")
        .arg("1")
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .output()
        .expect("failed to run count_ngrams");

    assert_success(&output);
    let counts = stdout(&output);
    assert!(counts.contains("2\ta\n"), "{counts}");
    assert!(counts.contains("1\tb\n"), "{counts}");
    assert!(counts.contains("1\tc\n"), "{counts}");
}

#[test]
fn fragment_reads_jsonl_text_directory() {
    let temp = TempDir::new("fragment-jsonl-dir");
    let input = write_jsonl_text_dir(&temp, "input", &["looking on", "a little"]);
    let model = fixture("lm/test.arpa");

    let output = Command::new(env!("CARGO_BIN_EXE_fragment"))
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .arg(&model)
        .output()
        .expect("failed to run fragment");

    assert_success(&output);
    assert_eq!(stdout(&output).lines().count(), 2);
}

#[test]
fn benchmark_reads_parquet_text_directory() {
    let temp = TempDir::new("benchmark-parquet-dir");
    let input = temp.path().join("input");
    fs::create_dir(&input).expect("failed to create input directory");
    write_parquet(&input.join("part.parquet"), ["looking on", "a little"]);
    let model = fixture("lm/test.arpa");

    let output = Command::new(env!("CARGO_BIN_EXE_kenlm_benchmark"))
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .arg(&model)
        .output()
        .expect("failed to run kenlm_benchmark");

    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("sentences=2"), "{text}");
}

#[test]
fn profile_reads_jsonl_text_directory() {
    let temp = TempDir::new("profile-jsonl-dir");
    let input = write_jsonl_text_dir(&temp, "input", &["looking on", "a little"]);
    let model = fixture("lm/test.arpa");

    let output = Command::new(env!("CARGO_BIN_EXE_kenlm_profile"))
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .arg(&model)
        .output()
        .expect("failed to run kenlm_profile");

    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("sentences_per_repeat=2"), "{text}");
}

#[test]
fn lmplz_writes_intermediate_files_without_arpa_by_default() {
    let temp = TempDir::new("lmplz-intermediate");
    let base = temp.path().join("model");

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--intermediate",
            base.to_str().unwrap(),
        ],
        "a b\na c\n",
    );

    assert_success(&output);
    assert_eq!(stdout(&output), "");
    let metadata =
        fs::read_to_string(temp.path().join("model.kenlm_intermediate")).expect("missing metadata");
    assert!(metadata.contains("KenLM intermediate binary file"));
    assert!(metadata.contains("Payload pb"));
    assert!(temp.path().join("model.vocab").exists());
    assert!(temp.path().join("model.1").exists());
    assert!(temp.path().join("model.2").exists());
}

#[test]
fn lmplz_rejects_reserved_symbols_by_default() {
    let output = run_with_stdin(env!("CARGO_BIN_EXE_lmplz"), &["-o", "2"], "a <s> b\n");

    assert!(!output.status.success());
    assert!(stderr(&output).contains("reserved special symbol <s>"));
    assert!(!stdout(&output).contains("\\data\\"));
}

#[test]
fn lmplz_skip_symbols_ignores_reserved_symbols() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--skip_symbols"],
        "a <s> b </s> <unk>\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    // <unk> is always listed but, unlike words, never follows anything.
    assert!(arpa.contains("ngram 1=5"), "{arpa}");
    assert!(arpa.contains("ngram 2=3"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(!arpa.contains(" <unk>"), "{arpa}");
}

#[test]
fn lmplz_prune_removes_low_count_higher_order_ngrams() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "3", "--add-k", "0.5", "--prune", "0", "0", "1"],
        "a b c\na b c\na b d\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b c"), "{arpa}");
    assert!(!arpa.contains("a b d"), "{arpa}");
}

#[test]
fn lmplz_prune_rejects_decreasing_thresholds() {
    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("3")
        .arg("--prune")
        .arg("0")
        .arg("2")
        .arg("1")
        .output()
        .expect("failed to run lmplz");

    assert!(!output.status.success());
    assert!(stderr(&output).contains("non-decreasing"));
}

#[test]
fn lmplz_prune_rejects_too_many_thresholds() {
    let output = Command::new(env!("CARGO_BIN_EXE_lmplz"))
        .arg("-o")
        .arg("2")
        .arg("--prune")
        .arg("0")
        .arg("1")
        .arg("2")
        .output()
        .expect("failed to run lmplz");

    assert!(!output.status.success());
    assert!(stderr(&output).contains("too many pruning thresholds"));
}

#[test]
fn dump_counts_decodes_binary_count_records() {
    let temp = TempDir::new("dump-counts");
    let counts = temp.path().join("counts.bin");
    let vocab = temp.path().join("vocab.bin");
    fs::write(&vocab, b"<unk>\0a\0b\0").expect("failed to write vocab fixture");

    let mut records = Vec::new();
    records.extend_from_slice(&1_u32.to_le_bytes());
    records.extend_from_slice(&2_u32.to_le_bytes());
    records.extend_from_slice(&7_u64.to_le_bytes());
    records.extend_from_slice(&2_u32.to_le_bytes());
    records.extend_from_slice(&1_u32.to_le_bytes());
    records.extend_from_slice(&3_u64.to_le_bytes());
    fs::write(&counts, records).expect("failed to write counts fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_dump_counts"))
        .arg(&counts)
        .arg(&vocab)
        .arg("2")
        .output()
        .expect("failed to run dump_counts");

    assert_success(&output);
    assert_eq!(stdout(&output), "a b 7\nb a 3\n");
}

#[test]
fn build_binary_writes_cache_that_query_can_load() {
    let temp = TempDir::new("build-binary");
    let source = fixture("lm/test.arpa");
    let cache = temp.path().join("model.rustbin");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("rust")
        .arg(&source)
        .arg(&cache)
        .output()
        .expect("failed to run build_binary");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&cache)
        .output()
        .expect("failed to inspect Rust binary cache");
    assert_success(&inspect);
    assert!(stdout(&inspect).contains("rust binary cache: order="));

    let arpa_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", source.to_str().unwrap()],
        "looking on\n",
    );
    let cache_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", cache.to_str().unwrap()],
        "looking on\n",
    );
    assert_success(&arpa_query);
    assert_success(&cache_query);
    assert_eq!(stdout(&arpa_query), stdout(&cache_query));
}

#[test]
fn build_binary_default_writes_probing_binary() {
    let temp = TempDir::new("build-binary-default-probing");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect default binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=Probing"),
        "{}",
        stdout(&inspect)
    );
}

#[test]
fn build_binary_accepts_cpp_compatibility_options() {
    let temp = TempDir::new("build-binary-cpp-options");
    let source = fixture("lm/test.arpa");
    let probing = temp.path().join("model.no-vocab.probing");
    let quant_trie = temp.path().join("model.quant-trie");

    let probing_build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-u")
        .arg("-12.5")
        .arg("-s")
        .arg("-i")
        .arg("-v")
        .arg("-w")
        .arg("after")
        .arg("-p")
        .arg("2.0")
        .arg("-T")
        .arg(temp.path())
        .arg("-S")
        .arg("1M")
        .arg(&source)
        .arg(&probing)
        .output()
        .expect("failed to run build_binary with probing options");
    assert_success(&probing_build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&probing)
        .output()
        .expect("failed to inspect no-vocab probing binary");
    assert_success(&inspect);
    assert!(stdout(&inspect).contains("has_vocabulary=false"));

    let trie_build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-q")
        .arg("8")
        .arg("-b")
        .arg("7")
        .arg("trie")
        .arg(&source)
        .arg(&quant_trie)
        .output()
        .expect("failed to run build_binary with trie options");
    assert_success(&trie_build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&quant_trie)
        .output()
        .expect("failed to inspect quant trie binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=QuantTrie"),
        "{}",
        stdout(&inspect)
    );
}

#[test]
fn build_binary_writes_plain_trie_that_query_can_load() {
    let temp = TempDir::new("build-binary-trie-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.trie.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("trie")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary trie");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect TRIE binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=Trie"),
        "{}",
        stdout(&inspect)
    );

    let arpa_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", source.to_str().unwrap()],
        "looking on a little more\n",
    );
    let trie_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&arpa_query);
    assert_success(&trie_query);
    assert_eq!(stdout(&arpa_query), stdout(&trie_query));
}

#[test]
fn build_binary_rejects_unigram_model_for_every_trie_variant() {
    let temp = TempDir::new("build-binary-unigram-trie");
    let source = temp.path().join("unigram.arpa");
    let binary = temp.path().join("model.binary");
    std::fs::write(
        &source,
        "\\data\\\nngram 1=4\n\n\\1-grams:\n-1\t<unk>\n-99\t<s>\n-1\t</s>\n-0.5\ta\n\n\\end\\\n",
    )
    .unwrap();

    for options in [
        &[][..],
        &["-a", "22"],
        &["-q", "8", "-b", "8"],
        &["-q", "8", "-b", "8", "-a", "22"],
    ] {
        let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
            .args(options)
            .arg("trie")
            .arg(&source)
            .arg(&binary)
            .output()
            .expect("failed to run build_binary");
        assert_eq!(build.status.code(), Some(1), "{options:?}");
        let message = String::from_utf8_lossy(&build.stderr);
        assert!(message.contains("at least a bigram model"), "{message}");
        assert!(!binary.exists(), "{options:?}");
    }
}

#[test]
fn build_binary_writes_probing_that_query_can_load() {
    let temp = TempDir::new("build-binary-probing-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.probing.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("probing")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary probing");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect PROBING binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=Probing"),
        "{}",
        stdout(&inspect)
    );

    let arpa_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", source.to_str().unwrap()],
        "looking on a little more\n",
    );
    let probing_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&arpa_query);
    assert_success(&probing_query);
    assert_eq!(stdout(&arpa_query), stdout(&probing_query));
}

#[test]
fn build_binary_writes_rest_probing_that_query_can_load() {
    let temp = TempDir::new("build-binary-rest-probing-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.rest-probing.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("rest_probing")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary rest_probing");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect REST_PROBING binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=RestProbing"),
        "{}",
        stdout(&inspect)
    );

    let arpa_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", source.to_str().unwrap()],
        "looking on a little more\n",
    );
    let rest_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&arpa_query);
    assert_success(&rest_query);
    assert_eq!(stdout(&arpa_query), stdout(&rest_query));
}

#[test]
fn build_binary_writes_rest_lower_probing_with_r_option() {
    let temp = TempDir::new("build-binary-rest-lower");
    let high = temp.path().join("high.arpa");
    let lower1 = temp.path().join("lower1.arpa");
    let lower2 = temp.path().join("lower2.arpa");
    let binary = temp.path().join("model.rest-lower.binary");
    fs::write(
        &high,
        "\\data\\
ngram 1=4
ngram 2=2
ngram 3=1

\\1-grams:
-0.1 <unk> -0.01
-0.2 a -0.02
-0.3 b -0.03
-0.4 c -0.04

\\2-grams:
-0.5 a b -0.05
-0.6 b c -0.06

\\3-grams:
-0.7 a b c

\\end\\
",
    )
    .expect("failed to write high-order ARPA fixture");
    fs::write(
        &lower1,
        "\\data\\
ngram 1=4

\\1-grams:
-1.0 <unk>
-1.1 a
-1.2 b
-1.3 c

\\end\\
",
    )
    .expect("failed to write lower unigram ARPA fixture");
    fs::write(
        &lower2,
        "\\data\\
ngram 1=4
ngram 2=1

\\1-grams:
-0.9 <unk> -0.10
-0.8 a -0.20
-0.7 b -0.30
-0.6 c -0.40

\\2-grams:
-2.5 a b

\\end\\
",
    )
    .expect("failed to write lower bigram ARPA fixture");

    let rest_files = format!("{} {}", lower1.display(), lower2.display());
    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-r")
        .arg(rest_files)
        .arg("probing")
        .arg(&high)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary -r probing");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect REST_LOWER binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=RestProbing"),
        "{}",
        stdout(&inspect)
    );

    let query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "a b c\n",
    );
    assert_success(&query);
    assert!(stdout(&query).contains("Summary:"), "{}", stdout(&query));
}

#[test]
fn build_binary_writes_quant_trie_that_query_can_load() {
    let temp = TempDir::new("build-binary-quant-trie-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.quant-trie.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-q")
        .arg("8")
        .arg("trie")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary -q trie");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect QUANT_TRIE binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=QuantTrie"),
        "{}",
        stdout(&inspect)
    );

    let query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&query);
    assert!(stdout(&query).contains("Summary:"), "{}", stdout(&query));
}

#[test]
fn build_binary_writes_array_trie_that_query_can_load() {
    let temp = TempDir::new("build-binary-array-trie-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.array-trie.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-a")
        .arg("255")
        .arg("trie")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary -a trie");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect ARRAY_TRIE binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=ArrayTrie"),
        "{}",
        stdout(&inspect)
    );

    let arpa_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", source.to_str().unwrap()],
        "looking on a little more\n",
    );
    let array_query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&arpa_query);
    assert_success(&array_query);
    assert_eq!(stdout(&arpa_query), stdout(&array_query));
}

#[test]
fn build_binary_writes_quant_array_trie_that_query_can_load() {
    let temp = TempDir::new("build-binary-quant-array-trie-query");
    let source = fixture("lm/test.arpa");
    let binary = temp.path().join("model.quant-array-trie.binary");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("-q")
        .arg("8")
        .arg("-a")
        .arg("255")
        .arg("trie")
        .arg(&source)
        .arg(&binary)
        .output()
        .expect("failed to run build_binary -q -a trie");
    assert_success(&build);

    let inspect = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&binary)
        .output()
        .expect("failed to inspect QUANT_ARRAY_TRIE binary");
    assert_success(&inspect);
    assert!(
        stdout(&inspect).contains("binary model: type=QuantArrayTrie"),
        "{}",
        stdout(&inspect)
    );

    let query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "summary", binary.to_str().unwrap()],
        "looking on a little more\n",
    );
    assert_success(&query);
    assert!(stdout(&query).contains("Summary:"), "{}", stdout(&query));
}

#[test]
fn build_binary_inspects_synthetic_no_vocab_kenlm_header() {
    let temp = TempDir::new("inspect-no-vocab-header");
    let model = temp.path().join("no-vocab.binary");
    write_synthetic_kenlm_header(&model, 2, 0, false, 0, &[3, 4], 0);

    let output = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&model)
        .output()
        .expect("failed to inspect synthetic KenLM header");

    assert_success(&output);
    let text = stdout(&output);
    assert!(
        text.contains(
            "binary model: type=Probing order=2 has_vocabulary=false search_version=0 counts=[3, 4]"
        ),
        "{text}"
    );
    assert!(
        text.contains("probing layout: unavailable (invalid KenLM binary header)"),
        "{text}"
    );
}

#[test]
fn build_binary_inspects_synthetic_trie_layout() {
    let temp = TempDir::new("inspect-trie-header");
    let model = temp.path().join("trie.binary");
    write_synthetic_kenlm_header(&model, 3, 2, true, 1, &[10, 20, 30], 757);

    let output = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg(&model)
        .output()
        .expect("failed to inspect synthetic TRIE header");

    assert_success(&output);
    let text = stdout(&output);
    assert!(
        text.contains(
            "binary model: type=Trie order=3 has_vocabulary=true search_version=1 counts=[10, 20, 30]"
        ),
        "{text}"
    );
    assert!(
        !text.contains("only PROBING/REST_PROBING binaries are layout-checked"),
        "{text}"
    );
    assert!(
        text.contains(
            "trie layout: vocab_offset=136 vocab_size=88 search_offset=224 search_size=533 vocab_string_offset=757"
        ),
        "{text}"
    );
}

#[test]
fn query_word_verbosity_prints_vocab_ids_from_rust_cache() {
    let temp = TempDir::new("query-cache-word-vocab");
    let source = fixture("lm/test.arpa");
    let cache = temp.path().join("model.rustbin");

    let build = Command::new(env!("CARGO_BIN_EXE_build_binary"))
        .arg("rust")
        .arg(&source)
        .arg(&cache)
        .output()
        .expect("failed to run build_binary");
    assert_success(&build);

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "word", cache.to_str().unwrap()],
        "looking notinvocab\n",
    );

    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("looking=23 "), "{text}");
    assert!(text.contains("notinvocab=0 "), "{text}");
    assert!(text.contains("</s>=3 "), "{text}");
    assert!(!text.contains("Total:"), "{text}");
    assert!(!text.contains("Summary:"), "{text}");
}

#[test]
fn lmplz_emits_modified_kneser_ney_arpa() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--mkn"],
        "a b\na c\nd b\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("ngram 1=7"), "{arpa}");
    assert!(arpa.contains("ngram 2=7"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_emits_estimated_modified_kneser_ney_arpa() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--mkn-estimate-discounts"],
        "a p\na p\na p\nb p\nb p\nb q\nb q\nc p\na q\na t\nb t\na r\nb s\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("ngram 2="), "{arpa}");
    assert!(arpa.contains("a p"), "{arpa}");
}

#[test]
fn lmplz_models_give_unknown_words_a_smoothed_probability() {
    let temp = TempDir::new("lmplz-unk");
    let model = temp.path().join("model.arpa");
    let lmplz = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--mkn",
            "--prune",
            "0",
            "1",
            "--arpa",
            model.to_str().unwrap(),
        ],
        "a b\na b\na c\nd b\n",
    );
    assert_success(&lmplz);

    let query = run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "word", model.to_str().unwrap()],
        "a c d zzz\n",
    );
    assert_success(&query);
    let scores = stdout(&query)
        .lines()
        .filter(|line| line.contains('='))
        .filter_map(|line| line.split(' ').nth(2)?.parse::<f32>().ok())
        .collect::<Vec<_>>();
    assert_eq!(scores.len(), 5, "{}", stdout(&query));
    assert!(scores.iter().all(|score| *score > -3.0), "{scores:?}");
}

#[test]
fn lmplz_estimated_mkn_uses_discount_fallback_for_sparse_counts() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--mkn-estimate-discounts",
            "--discount_fallback",
            "0.5",
            "1.0",
            "1.5",
        ],
        "a b\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("ngram 2="), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_discount_fallback_implies_estimated_mkn() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--discount_fallback"],
        "a b\n",
    );

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
}

#[test]
fn lmplz_discount_fallback_pads_missing_values() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--discount_fallback", "0.4"],
        "a b\n",
    );

    assert_success(&output);
    assert!(stdout(&output).contains("\\data\\"));
}

#[test]
fn lmplz_discount_fallback_rejects_too_many_values() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--discount_fallback", "0.5", "1.0", "1.5", "1.7"],
        "a b\n",
    );

    assert!(!output.status.success());
    assert!(stderr(&output).contains("unexpected argument"));
}

#[test]
fn lmplz_discount_fallback_rejects_out_of_range_values() {
    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &["-o", "2", "--discount_fallback", "1.2"],
        "a b\n",
    );

    assert!(!output.status.success());
    assert!(stderr(&output).contains("D1 must be finite and in [0, 1]"));
}

#[test]
fn filter_raw_multiple_writes_one_output_per_vocab_line() {
    let temp = TempDir::new("filter-raw-multiple");
    let vocab = temp.path().join("vocab.txt");
    let raw = temp.path().join("counts.raw");
    let output_prefix = temp.path().join("filtered.");

    fs::write(&vocab, "looking on\nlooking little\n").expect("failed to write vocab fixture");
    fs::write(
        &raw,
        "looking on\t7\nlooking little\t3\nlooking away\t2\n<s> looking\t5\n",
    )
    .expect("failed to write raw fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_filter"))
        .arg("multiple")
        .arg("raw")
        .arg(format!("vocab:{}", vocab.display()))
        .arg(format!("model:{}", raw.display()))
        .arg(&output_prefix)
        .output()
        .expect("failed to run filter");
    assert_success(&output);

    let first = fs::read_to_string(temp.path().join("filtered.0")).expect("missing first output");
    let second = fs::read_to_string(temp.path().join("filtered.1")).expect("missing second output");

    assert!(first.contains("looking on\t7"));
    assert!(first.contains("<s> looking\t5"));
    assert!(!first.contains("looking little\t3"));
    assert!(second.contains("looking little\t3"));
    assert!(second.contains("<s> looking\t5"));
    assert!(!second.contains("looking on\t7"));
}

#[test]
fn filter_raw_phrase_multiple_writes_matching_sentence_outputs() {
    let temp = TempDir::new("filter-raw-phrase-multiple");
    let vocab = temp.path().join("phrases.txt");
    let raw = temp.path().join("counts.raw");
    let output_prefix = temp.path().join("filtered.");

    fs::write(&vocab, "a b\tc\nb c\n").expect("failed to write phrase vocab fixture");
    fs::write(&raw, "a b\t7\nb c\t5\na c\t3\n").expect("failed to write raw fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_filter"))
        .arg("multiple")
        .arg("phrase")
        .arg("raw")
        .arg(format!("vocab:{}", vocab.display()))
        .arg(format!("model:{}", raw.display()))
        .arg(&output_prefix)
        .output()
        .expect("failed to run phrase filter");
    assert_success(&output);

    let first = fs::read_to_string(temp.path().join("filtered.0")).expect("missing first output");
    let second = fs::read_to_string(temp.path().join("filtered.1")).expect("missing second output");

    assert!(first.contains("a b\t7"));
    assert!(first.contains("b c\t5"));
    assert!(!first.contains("a c\t3"));
    assert!(!second.contains("a b\t7"));
    assert!(second.contains("b c\t5"));
}

#[test]
fn filter_arpa_context_allows_filtered_targets() {
    let temp = TempDir::new("filter-arpa-context");
    let vocab = temp.path().join("vocab.txt");
    let output_path = temp.path().join("filtered.arpa");
    let model = fixture("lm/test.arpa");

    fs::write(&vocab, "looking on a little\n").expect("failed to write vocab fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_filter"))
        .arg("single")
        .arg("context")
        .arg("arpa")
        .arg(format!("vocab:{}", vocab.display()))
        .arg(format!("model:{}", model.display()))
        .arg(&output_path)
        .output()
        .expect("failed to run filter");
    assert_success(&output);

    let filtered = fs::read_to_string(&output_path).expect("missing filtered ARPA");
    assert!(filtered.contains("looking on a little\t-0.4771212"));
    assert!(filtered.contains("looking on a little more"));
    assert!(!filtered.contains("little more loin"));
    assert!(!filtered.contains("biarritz"));
}

#[test]
fn filter_arpa_phrase_union_keeps_assembled_ngrams() {
    let temp = TempDir::new("filter-arpa-phrase-union");
    let vocab = temp.path().join("phrases.txt");
    let output_path = temp.path().join("filtered.arpa");
    let model = fixture("lm/test.arpa");

    fs::write(&vocab, "looking on\ta little more\n").expect("failed to write phrase fixture");

    let output = Command::new(env!("CARGO_BIN_EXE_filter"))
        .arg("union")
        .arg("phrase")
        .arg("arpa")
        .arg(format!("vocab:{}", vocab.display()))
        .arg(format!("model:{}", model.display()))
        .arg(&output_path)
        .output()
        .expect("failed to run phrase ARPA filter");
    assert_success(&output);

    let filtered = fs::read_to_string(&output_path).expect("missing filtered ARPA");
    assert!(filtered.contains("looking on a little more"));
    assert!(!filtered.contains("biarritz"));
}

#[test]
fn filter_reads_vocab_from_stdin_and_accepts_compat_knobs() {
    let temp = TempDir::new("filter-stdin-vocab");
    let output_path = temp.path().join("filtered.arpa");
    let model = fixture("lm/test.arpa");

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_filter"),
        &[
            "single",
            "arpa",
            "threads:1",
            "batch_size:5000",
            &format!("model:{}", model.display()),
            output_path.to_str().unwrap(),
        ],
        "looking on a little\n",
    );

    assert_success(&output);
    let filtered = fs::read_to_string(&output_path).expect("missing filtered ARPA");
    assert!(filtered.contains("looking on a little\t-0.4771212"));
    assert!(!filtered.contains("biarritz"));
}

#[test]
fn filter_rejects_invalid_compat_knobs() {
    let temp = TempDir::new("filter-invalid-compat");
    let output_path = temp.path().join("filtered.arpa");
    let model = fixture("lm/test.arpa");

    let output = run_with_stdin(
        env!("CARGO_BIN_EXE_filter"),
        &[
            "single",
            "arpa",
            "threads:0",
            &format!("model:{}", model.display()),
            output_path.to_str().unwrap(),
        ],
        "looking\n",
    );

    assert!(!output.status.success());
    assert!(stderr(&output).contains("threads must be a positive integer"));
}

#[test]
fn interpolate_just_tune_prints_weights_without_arpa() {
    let temp = TempDir::new("interpolate-just-tune");
    let heldout = temp.path().join("heldout.txt");
    fs::write(&heldout, "looking on\n").expect("failed to write heldout fixture");

    let model = fixture("lm/test.arpa");
    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&model)
        .arg(&model)
        .arg("-t")
        .arg(&heldout)
        .arg("--just_tune")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let text = stdout(&output);
    let weights = text
        .split_whitespace()
        .map(|value| value.parse::<f64>().expect("weight was not numeric"))
        .collect::<Vec<_>>();
    assert_eq!(weights.len(), 2);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000001);
    assert!(!text.contains("\\data\\"));
}

#[test]
fn interpolate_tunes_from_jsonl_text_directory() {
    let temp = TempDir::new("interpolate-jsonl-dir");
    let input = write_jsonl_text_dir(&temp, "input", &["looking on", "looking on"]);
    let model = fixture("lm/test.arpa");

    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&model)
        .arg(&model)
        .arg("--text_dir")
        .arg(&input)
        .arg("--text_field")
        .arg("text")
        .arg("--just_tune")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let text = stdout(&output);
    let weights = text
        .split_whitespace()
        .map(|value| value.parse::<f64>().expect("weight was not numeric"))
        .collect::<Vec<_>>();
    assert_eq!(weights.len(), 2);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000001);
}

#[test]
fn interpolate_explicit_weights_writes_arpa() {
    let model = fixture("lm/test.arpa");
    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&model)
        .arg(&model)
        .arg("-w")
        .arg("0.25")
        .arg("0.75")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"));
    assert!(arpa.contains("ngram 5=4"));
    assert!(arpa.contains("-1.285941\tlooking\t-0.477121"));
    assert!(arpa.contains("-0.4638903\tlooking on\t-0.477121"));
}

#[test]
fn build_binary_keeps_ngrams_whose_context_is_missing() {
    let temp = TempDir::new("build-binary-missing-contexts");
    let arpa = fixture("lm/test.arpa");
    // `lm/test.arpa` has "also would consider" without "would consider".
    let sentence = "also would consider higher looking\n";
    let expected = stdout(&run_with_stdin(
        env!("CARGO_BIN_EXE_query"),
        &["-v", "sentence", arpa.to_str().unwrap()],
        sentence,
    ));
    assert!(expected.contains("Total: -17.609458"));
    for kind in ["probing", "trie"] {
        let path = temp.path().join(kind);
        let output = Command::new(env!("CARGO_BIN_EXE_build_binary"))
            .arg(kind)
            .arg(&arpa)
            .arg(&path)
            .output()
            .expect("failed to run build_binary");
        assert_success(&output);
        let scored = stdout(&run_with_stdin(
            env!("CARGO_BIN_EXE_query"),
            &["-v", "sentence", path.to_str().unwrap()],
            sentence,
        ));
        assert_eq!(scored, expected, "{kind}");
    }
}

#[test]
fn interpolate_reads_the_ngrams_of_binary_tries() {
    let temp = TempDir::new("interpolate-trie");
    let arpa = fixture("lm/test.arpa");
    let build = |kind: &str| {
        let path = temp.path().join(kind);
        let output = Command::new(env!("CARGO_BIN_EXE_build_binary"))
            .arg(kind)
            .arg(&arpa)
            .arg(&path)
            .output()
            .expect("failed to run build_binary");
        assert_success(&output);
        path
    };
    let interpolate = |first: &Path| {
        Command::new(env!("CARGO_BIN_EXE_interpolate"))
            .arg("-m")
            .arg(first)
            .arg(&arpa)
            .arg("-w")
            .arg("0.25")
            .arg("0.75")
            .output()
            .expect("failed to run interpolate")
    };

    // The bigrams of the trie count, so they keep their probability.
    let output = interpolate(&build("trie"));
    assert_success(&output);
    let text = stdout(&output);
    assert!(text.contains("-1.285941\tlooking\t-0.477121"));
    assert!(text.contains("-0.4638903\tlooking on\t-0.477121"));

    // Hash tables hold no words of n-grams, which is an error.
    let output = interpolate(&build("probing"));
    assert!(!output.status.success());
    assert!(stderr(&output).contains("hash tables"));
    assert!(!stdout(&output).contains("\\data\\"));
}

#[test]
fn interpolate_reads_intermediate_models_with_explicit_weights() {
    let temp = TempDir::new("interpolate-intermediate");
    let left = temp.path().join("left");
    let right = temp.path().join("right");

    let left_build = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--intermediate",
            left.to_str().unwrap(),
        ],
        "a b\na b\n",
    );
    assert_success(&left_build);
    let right_build = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--intermediate",
            right.to_str().unwrap(),
        ],
        "a c\na c\n",
    );
    assert_success(&right_build);

    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&left)
        .arg(&right)
        .arg("-w")
        .arg("0.4")
        .arg("0.6")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"), "{arpa}");
    assert!(arpa.contains("a b"), "{arpa}");
    assert!(arpa.contains("a c"), "{arpa}");
}

#[test]
fn interpolate_tunes_intermediate_models_from_heldout() {
    let temp = TempDir::new("interpolate-intermediate-tune");
    let left = temp.path().join("left");
    let right = temp.path().join("right");
    let heldout = temp.path().join("heldout.txt");
    fs::write(&heldout, "a b\na b\n").expect("failed to write heldout fixture");

    let left_build = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--intermediate",
            left.to_str().unwrap(),
        ],
        "a b\na b\n",
    );
    assert_success(&left_build);
    let right_build = run_with_stdin(
        env!("CARGO_BIN_EXE_lmplz"),
        &[
            "-o",
            "2",
            "--add-k",
            "0.5",
            "--intermediate",
            right.to_str().unwrap(),
        ],
        "x y\nx y\n",
    );
    assert_success(&right_build);

    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&left)
        .arg(&right)
        .arg("-t")
        .arg(&heldout)
        .arg("--just_tune")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let weights = stdout(&output)
        .split_whitespace()
        .map(|value| value.parse::<f64>().expect("weight was not numeric"))
        .collect::<Vec<_>>();
    assert_eq!(weights.len(), 2);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 0.000001);
    assert!(!stdout(&output).contains("\\data\\"));
}

#[test]
fn interpolate_accepts_resource_compat_options() {
    let temp = TempDir::new("interpolate-resource-options");
    let model = fixture("lm/test.arpa");
    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&model)
        .arg(&model)
        .arg("-w")
        .arg("0.25")
        .arg("0.75")
        .arg("-T")
        .arg(temp.path())
        .arg("-S")
        .arg("64M")
        .arg("--sort_block")
        .arg("8M")
        .output()
        .expect("failed to run interpolate");

    assert_success(&output);
    let arpa = stdout(&output);
    assert!(arpa.contains("\\data\\"));
    assert!(arpa.contains("ngram 5=4"));
}

#[test]
fn interpolate_rejects_just_tune_without_tuning_file() {
    let model = fixture("lm/test.arpa");
    let output = Command::new(env!("CARGO_BIN_EXE_interpolate"))
        .arg("-m")
        .arg(&model)
        .arg(&model)
        .arg("-w")
        .arg("0.5")
        .arg("0.5")
        .arg("--just_tune")
        .output()
        .expect("failed to run interpolate");

    assert!(!output.status.success());
    assert!(stderr(&output).contains("--tuning <FILE>|--text_dir <DIR>"));
    assert!(!stdout(&output).contains("\\data\\"));
}

fn write_synthetic_kenlm_header(
    path: &Path,
    order: u8,
    model_type: u32,
    has_vocabulary: bool,
    search_version: u32,
    counts: &[u64],
    min_len: usize,
) {
    const BINARY_MAGIC_BYTES: &[u8] = b"mmap lm http://kheafield.com/code format version 5\n\0";
    const BINARY_SANITY_SIZE: usize = 88;
    const FIXED_WIDTH_PARAMETERS_SIZE: usize = 20;

    assert_eq!(usize::from(order), counts.len());
    let mut bytes = vec![0_u8; BINARY_SANITY_SIZE + FIXED_WIDTH_PARAMETERS_SIZE];
    bytes[..BINARY_MAGIC_BYTES.len()].copy_from_slice(BINARY_MAGIC_BYTES);
    bytes[BINARY_SANITY_SIZE] = order;
    bytes[BINARY_SANITY_SIZE + 4..BINARY_SANITY_SIZE + 8].copy_from_slice(&1.5_f32.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 8..BINARY_SANITY_SIZE + 12]
        .copy_from_slice(&model_type.to_le_bytes());
    bytes[BINARY_SANITY_SIZE + 12] = u8::from(has_vocabulary);
    bytes[BINARY_SANITY_SIZE + 16..BINARY_SANITY_SIZE + 20]
        .copy_from_slice(&search_version.to_le_bytes());
    for count in counts {
        bytes.extend_from_slice(&count.to_le_bytes());
    }
    bytes.resize(bytes.len().max(min_len), 0);
    fs::write(path, bytes).expect("failed to write synthetic KenLM header");
}

#[test]
fn all_tools_have_help_and_reject_unknown_options() {
    for bin in [
        env!("CARGO_BIN_EXE_build_binary"),
        env!("CARGO_BIN_EXE_count_ngrams"),
        env!("CARGO_BIN_EXE_dump_counts"),
        env!("CARGO_BIN_EXE_filter"),
        env!("CARGO_BIN_EXE_fragment"),
        env!("CARGO_BIN_EXE_interpolate"),
        env!("CARGO_BIN_EXE_kenlm_benchmark"),
        env!("CARGO_BIN_EXE_kenlm_profile"),
        env!("CARGO_BIN_EXE_lmplz"),
        env!("CARGO_BIN_EXE_phrase_table_vocab"),
        env!("CARGO_BIN_EXE_query"),
    ] {
        for option in ["-h", "--help"] {
            let output = run_with_stdin(bin, &[option], "");
            assert_success(&output);
            let help = String::from_utf8_lossy(&output.stdout);
            assert!(help.contains("Usage: "), "{bin}: {help}");
        }
        let output = run_with_stdin(bin, &["--version"], "");
        assert_success(&output);
        assert!(String::from_utf8_lossy(&output.stdout).contains(env!("CARGO_PKG_VERSION")));

        for args in [["--bogus"].as_slice(), &[]] {
            let output = run_with_stdin(bin, args, "");
            assert_eq!(output.status.code(), Some(2), "{bin} {args:?}");
            assert!(output.stdout.is_empty());
            assert!(stderr(&output).contains("error: "), "{bin} {args:?}");
        }
    }
}

#[test]
fn options_that_exclude_each_other_are_rejected() {
    let interpolate = env!("CARGO_BIN_EXE_interpolate");
    let query = env!("CARGO_BIN_EXE_query");
    let filter = env!("CARGO_BIN_EXE_filter");
    let build_binary = env!("CARGO_BIN_EXE_build_binary");
    for (bin, args) in [
        (interpolate, "-m a -w 1 -t text"),
        (interpolate, "-m a -w 1 --text_field text"),
        (interpolate, "-m a -t text --text_dir dir --text_field text"),
        (interpolate, "-m a"),
        (query, "--text text --text_dir dir --text_field text model"),
        (query, "--text_dir dir model"),
        (query, "--text_field text model"),
        (filter, "phrase single vocab:a model:b out"),
        (filter, "single model:a model:b out"),
        (build_binary, "-b 5 trie model out"),
        (build_binary, "bad model out"),
    ] {
        let output = run_with_stdin(bin, &args.split(' ').collect::<Vec<_>>(), "");
        assert_eq!(output.status.code(), Some(2), "{args}: {}", stderr(&output));
    }
}
