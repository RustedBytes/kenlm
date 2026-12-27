use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use kenlm_core::format::{
    ModelType, probing_binary_layout, read_binary_metadata, trie_binary_layout,
};
use kenlm_core::{Model, write_arpa_entries};

#[test]
fn reads_cpp_build_binary_probing_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ PROBING binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-probing-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("probing")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ PROBING binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ PROBING binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ PROBING binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.order, 5);
    assert_eq!(metadata.model_type, ModelType::Probing);
    assert!(metadata.has_vocabulary);
    assert_eq!(metadata.search_version, 0);
    assert_eq!(metadata.counts, vec![37, 47, 11, 6, 4]);
    assert!(
        (metadata.probing_multiplier - 1.5).abs() < f32::EPSILON,
        "unexpected probing multiplier: {}",
        metadata.probing_multiplier
    );

    let layout = probing_binary_layout(&output_path)
        .expect("C++ PROBING binary layout should be computable")
        .expect("C++ build_binary output should have a probing layout");
    let file_size = std::fs::metadata(&output_path)
        .expect("C++ PROBING binary should still exist")
        .len() as usize;

    assert_eq!(layout.header_offset, 0);
    assert_eq!(layout.vocab_offset % 8, 0);
    assert_eq!(
        layout.search_offset,
        layout.vocab_offset + layout.vocab_size
    );
    assert_eq!(layout.unigram_offset, layout.search_offset);
    assert_eq!(
        layout.vocab_string_offset,
        layout.search_offset + layout.search_size
    );
    assert!(layout.vocab_size > 0);
    assert!(layout.search_size > layout.unigram_size);
    assert!(layout.unigram_size > 0);
    assert_eq!(layout.middle_table_offsets.len(), metadata.order - 2);
    assert!(layout.longest_table_offset.is_some());
    assert!(layout.vocab_string_offset <= file_size);

    let arpa_model = Model::load(&arpa_path).expect("fixture ARPA should load");
    let probing_model = Model::load(&output_path).expect("C++ PROBING binary should load");
    assert_eq!(probing_model.order(), arpa_model.order());
    assert_eq!(
        probing_model.vocabulary().index("looking"),
        arpa_model.vocabulary().index("looking")
    );
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let arpa_score = arpa_model.score_sentence(sentence, true, true);
        let probing_score = probing_model.score_sentence(sentence, true, true);
        assert!(
            (arpa_score - probing_score).abs() < 0.0001,
            "{sentence:?}: ARPA score {arpa_score} != PROBING score {probing_score}"
        );
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn reads_cpp_build_binary_rest_probing_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ REST_PROBING binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-rest-probing-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));
    let lower_models = write_lower_order_models(&arpa_path, &output_path);
    let rest_files = lower_models
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(" ");

    let output = Command::new(&build_binary)
        .arg("-r")
        .arg(rest_files)
        .arg("probing")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();
    for path in &lower_models {
        let _ = std::fs::remove_file(path);
    }

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ REST_PROBING binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ REST_PROBING binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ REST_PROBING binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::RestProbing);
    assert!(metadata.has_vocabulary);

    let layout = probing_binary_layout(&output_path)
        .expect("C++ REST_PROBING binary layout should be computable")
        .expect("C++ build_binary output should have a REST_PROBING layout");
    assert_eq!(layout.unigram_size, (metadata.counts[0] as usize + 1) * 12);
    assert_eq!(layout.middle_table_offsets.len(), metadata.order - 2);
    assert!(layout.longest_table_offset.is_some());

    let arpa_model = Model::load(&arpa_path).expect("fixture ARPA should load");
    let rest_model = Model::load(&output_path).expect("C++ REST_PROBING binary should load");
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let arpa_score = arpa_model.score_sentence(sentence, true, true);
        let rest_score = rest_model.score_sentence(sentence, true, true);
        assert!(
            (arpa_score - rest_score).abs() < 0.0001,
            "{sentence:?}: ARPA score {arpa_score} != REST_PROBING score {rest_score}"
        );
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn scores_cpp_build_binary_probing_without_vocab_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ no-vocab PROBING binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-probing-no-vocab-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("-v")
        .arg("probing")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ no-vocab PROBING binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ no-vocab PROBING binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ no-vocab PROBING binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::Probing);
    assert!(!metadata.has_vocabulary);

    let arpa_model = Model::load(&arpa_path).expect("fixture ARPA should load");
    let probing_model = Model::load(&output_path).expect("C++ no-vocab PROBING binary should load");
    // The hashed vocabulary answers lookups without the strings.
    assert_eq!(
        probing_model.vocabulary().index("looking"),
        arpa_model.vocabulary().index("looking")
    );
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let arpa_score = arpa_model.score_sentence(sentence, true, true);
        let probing_score = probing_model.score_sentence(sentence, true, true);
        assert!(
            (arpa_score - probing_score).abs() < 0.0001,
            "{sentence:?}: ARPA score {arpa_score} != no-vocab PROBING score {probing_score}"
        );
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn reads_cpp_build_binary_trie_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ TRIE binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-trie-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("trie")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ TRIE binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ TRIE binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ TRIE binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::Trie);
    assert!(metadata.has_vocabulary);
    assert_eq!(metadata.search_version, 1);

    let layout = trie_binary_layout(&output_path)
        .expect("C++ TRIE binary layout should be computable")
        .expect("C++ build_binary output should have a TRIE layout");
    assert_eq!(layout.unigram_size, (metadata.counts[0] as usize + 2) * 16);
    assert_eq!(layout.middle_offsets.len(), metadata.order - 2);
    assert!(layout.longest_offset.is_some());

    let arpa_model = Model::load(&arpa_path).expect("fixture ARPA should load");
    let trie_model = Model::load(&output_path).expect("C++ TRIE binary should load");
    assert_eq!(trie_model.order(), arpa_model.order());
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let arpa_score = arpa_model.score_sentence(sentence, true, true);
        let trie_score = trie_model.score_sentence(sentence, true, true);
        assert!(
            (arpa_score - trie_score).abs() < 0.0001,
            "{sentence:?}: ARPA score {arpa_score} != TRIE score {trie_score}"
        );
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn reads_cpp_build_binary_quant_trie_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ QUANT_TRIE binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-quant-trie-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("-q")
        .arg("8")
        .arg("trie")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ QUANT_TRIE binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ QUANT_TRIE binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ QUANT_TRIE binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::QuantTrie);
    assert_eq!(metadata.search_version, 1);
    assert_eq!(metadata.quant_bits, Some((8, 8)));

    let layout = trie_binary_layout(&output_path)
        .expect("C++ QUANT_TRIE binary layout should be computable")
        .expect("C++ build_binary output should have a QUANT_TRIE layout");
    assert_eq!(layout.quant_offset, Some(layout.search_offset));
    assert!(layout.quant_size > 8);
    assert_eq!(
        layout.unigram_offset,
        layout.search_offset + layout.quant_size
    );

    let quant_model = Model::load(&output_path).expect("C++ QUANT_TRIE binary should load");
    assert_eq!(quant_model.order(), 5);
    for score in quant_model.full_scores("looking on a little more", true, true) {
        assert!(score.log_prob.is_finite());
        assert!(score.ngram_length > 0);
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn reads_cpp_build_binary_array_trie_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ ARRAY_TRIE binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-array-trie-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("-a")
        .arg("255")
        .arg("trie")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ ARRAY_TRIE binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ ARRAY_TRIE binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ ARRAY_TRIE binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::ArrayTrie);
    assert_eq!(metadata.search_version, 1);
    assert_eq!(metadata.array_bits, Some(255));

    let layout = trie_binary_layout(&output_path)
        .expect("C++ ARRAY_TRIE binary layout should be computable")
        .expect("C++ build_binary output should have an ARRAY_TRIE layout");
    assert_eq!(layout.middle_offsets.len(), metadata.order - 2);
    assert_eq!(layout.middle_bhiksha_offsets.len(), metadata.order - 2);
    assert!(layout.middle_bhiksha_offsets.iter().all(Option::is_some));
    assert!(layout.longest_offset.is_some());

    let arpa_model = Model::load(&arpa_path).expect("fixture ARPA should load");
    let array_model = Model::load(&output_path).expect("C++ ARRAY_TRIE binary should load");
    for sentence in [
        "looking on a little more",
        "however they looked",
        "notinvocab however",
    ] {
        let arpa_score = arpa_model.score_sentence(sentence, true, true);
        let array_score = array_model.score_sentence(sentence, true, true);
        assert!(
            (arpa_score - array_score).abs() < 0.0001,
            "{sentence:?}: ARPA score {arpa_score} != ARRAY_TRIE score {array_score}"
        );
    }

    let _ = std::fs::remove_file(output_path);
}

#[test]
fn reads_cpp_build_binary_quant_array_trie_output_when_available() {
    let Some(build_binary) = find_build_binary() else {
        eprintln!(
            "skipping C++ QUANT_ARRAY_TRIE binary parity test: set KENLM_CPP_BUILD_BINARY to a build_binary executable"
        );
        return;
    };

    let arpa_path = workspace_root().join("lm/test.arpa");
    let output_path = std::env::temp_dir().join(format!(
        "kenlm-cpp-quant-array-trie-parity-{}-{}.binary",
        std::process::id(),
        unique_suffix()
    ));

    let output = Command::new(&build_binary)
        .arg("-q")
        .arg("8")
        .arg("-a")
        .arg("255")
        .arg("trie")
        .arg(&arpa_path)
        .arg(&output_path)
        .output();

    let output = match output {
        Ok(output) => output,
        Err(error) if explicit_build_binary().is_none() => {
            eprintln!(
                "skipping C++ QUANT_ARRAY_TRIE binary parity test: could not execute {}: {error}",
                build_binary.display()
            );
            return;
        }
        Err(error) => panic!(
            "failed to execute explicit C++ build_binary {}: {error}",
            build_binary.display()
        ),
    };

    if !output.status.success() {
        let message = command_output_message(&build_binary, &output);
        let _ = std::fs::remove_file(&output_path);
        if explicit_build_binary().is_none() {
            eprintln!("skipping C++ QUANT_ARRAY_TRIE binary parity test: {message}");
            return;
        }
        panic!("{message}");
    }

    let metadata = read_binary_metadata(&output_path)
        .expect("C++ QUANT_ARRAY_TRIE binary metadata should be readable")
        .expect("C++ build_binary output should be recognized as a KenLM binary");
    assert_eq!(metadata.model_type, ModelType::QuantArrayTrie);
    assert_eq!(metadata.search_version, 1);
    assert_eq!(metadata.quant_bits, Some((8, 8)));
    assert_eq!(metadata.array_bits, Some(255));

    let layout = trie_binary_layout(&output_path)
        .expect("C++ QUANT_ARRAY_TRIE binary layout should be computable")
        .expect("C++ build_binary output should have a QUANT_ARRAY_TRIE layout");
    assert_eq!(layout.quant_offset, Some(layout.search_offset));
    assert!(layout.quant_size > 8);
    assert_eq!(layout.middle_offsets.len(), metadata.order - 2);
    assert!(layout.middle_bhiksha_offsets.iter().all(Option::is_some));

    let quant_array_model =
        Model::load(&output_path).expect("C++ QUANT_ARRAY_TRIE binary should load");
    assert_eq!(quant_array_model.order(), 5);
    for score in quant_array_model.full_scores("looking on a little more", true, true) {
        assert!(score.log_prob.is_finite());
        assert!(score.ngram_length > 0);
    }

    let _ = std::fs::remove_file(output_path);
}

/// Path of C++ `build_binary`, or `None` to skip the test. CI sets
/// `KENLM_REQUIRE_CPP` so that a missing binary cannot go unnoticed.
fn find_build_binary() -> Option<PathBuf> {
    let path = locate_build_binary();
    assert!(
        path.is_some() || std::env::var_os("KENLM_REQUIRE_CPP").is_none(),
        "KENLM_REQUIRE_CPP is set, but C++ build_binary was not found"
    );
    path
}

fn locate_build_binary() -> Option<PathBuf> {
    if let Some(path) = explicit_build_binary() {
        return Some(path);
    }

    let root = workspace_root();
    [
        root.join("build/bin/build_binary"),
        root.join("build/lm/build_binary"),
        root.join("build/build_binary"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .or_else(find_build_binary_on_path)
}

/// Truncates an ARPA file to every order between one and its own.
///
/// The truncated models score like the full one, so rest costs do not change
/// any probability.
fn write_lower_order_models(arpa_path: &Path, prefix: &Path) -> Vec<PathBuf> {
    let model = Model::load(arpa_path).expect("fixture ARPA should load");
    (1..model.order())
        .map(|order| {
            let entries = model
                .ngrams()
                .unwrap()
                .into_iter()
                .filter(|entry| entry.words.len() <= order)
                .map(|mut entry| {
                    if entry.words.len() == order {
                        entry.backoff = None;
                    }
                    entry
                })
                .collect::<Vec<_>>();
            let path = prefix.with_extension(format!("{order}.arpa"));
            let mut file = std::fs::File::create(&path).expect("temporary ARPA is writable");
            write_arpa_entries(order, entries.iter(), &mut file).expect("ARPA should be written");
            path
        })
        .collect()
}

fn explicit_build_binary() -> Option<PathBuf> {
    ["KENLM_CPP_BUILD_BINARY", "KENLM_BUILD_BINARY"]
        .into_iter()
        .find_map(|name| std::env::var_os(name).map(PathBuf::from))
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("kenlm-core should live two levels below the workspace root")
        .to_path_buf()
}

fn find_build_binary_on_path() -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    std::env::split_paths(&paths)
        .map(|dir| dir.join("build_binary"))
        .find(|path| path.is_file())
}

fn unique_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock should be after the Unix epoch")
        .as_nanos()
}

fn command_output_message(build_binary: &Path, output: &Output) -> String {
    format!(
        "{} exited with {}\nstdout:\n{}\nstderr:\n{}",
        build_binary.display(),
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}
