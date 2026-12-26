# kenlm

[![crates.io](https://img.shields.io/crates/v/kenlm.svg)](https://crates.io/crates/kenlm)
[![docs.rs](https://docs.rs/kenlm/badge.svg)](https://docs.rs/kenlm)
[![CI](https://github.com/RustedBytes/kenlm/actions/workflows/ci.yml/badge.svg)](https://github.com/RustedBytes/kenlm/actions/workflows/ci.yml)

[KenLM](https://kheafield.com/code/kenlm/) n-gram language models in Rust,
without a C++ toolchain or Boost. Use it to rescore speech recognition or
translation hypotheses, to measure perplexity, or to train models.

- Loads ARPA files and all KenLM binary formats, and scores like C++ KenLM.
- Memory-maps binary models, so that processes share one copy.
- Writes ARPA files and all KenLM binary formats.
- Estimates modified Kneser-Ney models from text in limited memory.

This is an independent project, not the official KenLM.

## Score sentences

```sh
cargo add kenlm
```

```rust,no_run
use kenlm::Model;

fn main() -> kenlm::Result<()> {
    let model = Model::load("model.arpa")?;

    // Log10 probability with the beginning and the end of the sentence.
    println!("{}", model.score_sentence("this is a sentence .", true, true));
    println!("{}", model.perplexity("this is a sentence ."));

    for word in model.full_scores("this is a sentence .", true, true) {
        println!("{} {} {}", word.log_prob, word.ngram_length, word.oov);
    }
    Ok(())
}
```

Decoders score word by word and keep a state for every hypothesis:

```rust
fn rescore(model: &kenlm::Model, words: &[&str]) -> f32 {
    let mut state = model.begin_sentence_state();
    let mut total = 0.0;
    for word in words {
        let (score, next) = model.score(&state, word);
        total += score;
        state = next;
    }
    total + model.score(&state, "</s>").0
}
```

## Train a model

```sh
cargo add kenlm --features build
```

```rust,no_run
use std::fs::File;
use std::io::{BufReader, BufWriter};

use kenlm::build::{
    ExternalCountConfig, ExternalEstimateConfig, Smoothing, write_arpa_entries_external,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let temporary = ExternalCountConfig::new(std::env::temp_dir().join("kenlm"), 1_000_000)
        .with_memory_bytes(1 << 30);
    let mut config = ExternalEstimateConfig::new(3, temporary);
    config.smoothing = Smoothing::ModifiedKneserNeyEstimated;

    // One sentence per line, with words separated by spaces.
    let corpus = BufReader::new(File::open("corpus.txt")?);
    let mut arpa = BufWriter::new(File::create("model.arpa")?);
    write_arpa_entries_external(corpus, config, &mut arpa)?;
    drop(arpa);

    // Binary models load faster and need less memory.
    kenlm::Model::load("model.arpa")?.write_kenlm_trie_binary("model.bin")?;
    Ok(())
}
```

The [kenlm-cli](https://crates.io/crates/kenlm-cli) crate has the command-line
tools `lmplz`, `build_binary`, `query` and others.

## Binary formats

| Writer | Speed | Size | Scores |
|---|---|---|---|
| `write_kenlm_probing_binary` | fastest | largest | exact |
| `write_kenlm_trie_binary` | slower | small | exact |
| `write_kenlm_quant_array_trie_binary` | slowest | smallest | rounded |

C++ KenLM can read these files. A model loaded from one of them holds only
hashes and cannot be converted, so keep the ARPA file.

## Cargo features

| Feature | Default | Purpose |
|---|---|---|
| `compression` | yes | Read ARPA files compressed with `gzip`, `bzip2`, `xz` or `zstd`; each is a feature, too |
| `build` | no | Estimate models from text |
| `filter` | no | Filter models by vocabulary |
| `interpolate` | no | Combine models |

## Good to know

- Scores are base 10 logarithms.
- Text must be tokenized and normalized like the training corpus. Only ASCII
  whitespace and NUL separate words: a no-break space is part of a word.
- Do not modify a binary file while a model uses it. Replace it by renaming a
  new file over it, as the writers do.
- The library reports progress with the [`log`](https://docs.rs/log) crate.

## License

LGPL-2.1-or-later, like KenLM itself.
