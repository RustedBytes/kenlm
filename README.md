# kenlm

[KenLM](https://kheafield.com/code/kenlm/) n-gram language models in Rust: a
library, command-line tools, a Python extension and mobile bindings.

## Rust Usage

```rust
let model = kenlm::Model::load("lm/test.arpa")?;
println!("{}", model.score_sentence("this is a sentence .", true, true));
```

| Crate | Purpose |
|---|---|
| [kenlm](crates/kenlm) | Start here: re-exports the libraries below |
| [kenlm-core](crates/kenlm-core) | Load, score and write models |
| [kenlm-build](crates/kenlm-build) | Estimate models from text |
| [kenlm-filter](crates/kenlm-filter) | Filter models by vocabulary |
| [kenlm-interpolate](crates/kenlm-interpolate) | Combine models |
| [kenlm-cli](crates/kenlm-cli) | Command-line tools |

See [CHANGELOG.md](CHANGELOG.md) for changes.

## Building

The Python package is named `kenlm`; the import name remains `kenlm`.
Builds are handled by maturin through [pyproject.toml](pyproject.toml), which
points at `crates/kenlm-python/Cargo.toml`.

```bash
python -m pip install maturin
maturin develop
python -c "import kenlm; print(kenlm.__name__)"
```

GitHub releases have wheels for Python 3.10 and later on Linux, macOS and
Windows. To build one yourself:

```bash
maturin build --release
```

The Rust command-line tools can be run with Cargo:

```bash
cargo run -p kenlm-cli --bin query -- lm/test.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn <text >text.arpa
cargo run -p kenlm-cli --bin build_binary -- trie lm/test.arpa test.binary
```

## Features

* ARPA model loading, scoring, vocabulary lookup, and ARPA writing.
* Python packaging and bindings through PyO3/maturin.
* Mobile bindings through the `kenlm-mobile` native library, C header, Swift
  wrapper, and Kotlin/JNI wrapper.
* `query`, `fragment`, `kenlm_benchmark`, `build_binary`, `lmplz`,
  `count_ngrams`, `dump_counts`, `filter`, `phrase_table_vocab`, and
  `interpolate` command-line entry points.
* External spill/sort `lmplz` estimation with streaming sorted-run count merge,
  Modified Kneser-Ney smoothing by default, MLE/add-k compatibility modes,
  count pruning, vocabulary limiting, and ARPA header comments.
* KenLM `pb` intermediate file read/write support and intermediate-based
  interpolation.
* Rust-native binary cache writing/loading.
* KenLM mmap binary recognition, direct loading/scoring, and writing for
  PROBING, REST_PROBING, TRIE, QUANT_TRIE, ARRAY_TRIE, and
  QUANT_ARRAY_TRIE models.

The files under `lm/` are test fixtures used by the Rust tests:
`lm/test.arpa`, `lm/test_nounk.arpa`, and `lm/common/test_data`.

## Estimation

```bash
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn <text >text.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn -T /tmp/kenlm -S 1G <text >text.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn-estimate-discounts <text >text.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn --prune 0 1 1 2 2 <text >text.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn --text text --arpa text.arpa
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn --intermediate text.kenlm <text
cargo run -p kenlm-cli --bin lmplz -- -o 5 --mkn --text_filter filter.lua <text >text.arpa
```

`--text_filter` runs a Piccolo Lua script once, then calls the returned
function for each corpus row before n-gram counting. Return `nil` to skip a
row.

```lua
return function(text, line_number)
  text = kenlm.lower(text)
  text = kenlm.remove_punctuation(text)
  return kenlm.collapse_whitespace(text)
end
```

Kneser-Ney smoothing streams through temporary files: `-S` limits the memory for
sorting (1 GiB by default) and only the vocabulary comes on top. `--add-k` keeps
all counts in memory. `--prune`, `--limit_vocab_file`, `--interpolate_unigrams`
and `--vocab_pad` work as in C++ `lmplz`, and models always contain `<unk>`.

Only ASCII whitespace and NUL separate tokens, as in C++ KenLM. Unicode spaces
such as U+00A0 are part of a word, so normalize them first if that is not what
you want, for example with `kenlm.collapse_whitespace` in a text filter.

## Loading Models

KenLM binary files are memory-mapped, so processes share one copy of a model.
Replace such files by renaming a new one over them, as `build_binary` does;
modifying a loaded file in place can crash the process. `Config.load_method`
selects `READ` to copy the file into memory instead.

Files in the `rust` cache format carry a checksum. The KenLM formats have no room
for one: damaged headers are rejected, but damaged scores go unnoticed.

## Filtering

The Rust filter supports ARPA/raw vocabulary filtering and phrase filtering
with `vocab:VOCAB` or vocabulary from stdin when `vocab:VOCAB` is omitted.

```bash
cargo run -p kenlm-cli --bin filter -- single model.arpa vocab:vocab.txt >filtered.arpa
```

## Python Usage

```python
import kenlm

model = kenlm.Model("lm/test.arpa")
print(model.score("this is a sentence .", bos=True, eos=True))
```

Loading and sentence scoring release the GIL, so threads can share a model.

See [python/example.py](python/example.py) for a small Python example.

## Mobile Bindings

The `kenlm-mobile` crate builds a native library for iOS and Android:

```bash
cargo build -p kenlm-mobile --release
```

Mobile builds disable compressed ARPA readers by default to keep native
artifacts smaller. Use plain `.arpa`, Rust/KenLM binary models, or enable
`kenlm-core` compression features in `crates/kenlm-mobile/Cargo.toml` if the app
must load `.gz`, `.bz2`, `.xz`, `.zst`, or `.zstd` ARPA files directly.

For iOS, build `kenlm-mobile` for the required Apple targets as a static
library and expose [kenlm_mobile.h](crates/kenlm-mobile/include/kenlm_mobile.h)
through your bridging header or module map. The Swift wrapper lives in
[mobile/ios/KenLM.swift](mobile/ios/KenLM.swift).

For Android, build the `cdylib` for your Android ABIs and package it as
`libkenlm_mobile.so`. The Kotlin/JNI wrapper lives in
[mobile/android/KenlmModel.kt](mobile/android/KenlmModel.kt) and loads
`kenlm_mobile` with `System.loadLibrary`.

The mobile bindings also include a CTC beam-search helper for ASR outputs. Pass
a flat `time_steps * labels.len()` matrix of log probabilities, the model's CTC
label strings, the blank index, and the word delimiter label. For
SentencePiece or BPE pieces, pass the word-start marker such as `▁` as the
delimiter: a label that starts with it begins a new word. The decoder
performs CTC prefix beam search, which adds up all alignments of a transcript,
and shallow-fusion scoring with KenLM when a word
delimiter completes a word; tune `lm_weight`, `word_insertion_score`, and
`beam_width` for your acoustic model.

## License

Copyright (c) 2026 Yehor Smoliakov

This is a Rust port of KenLM by Kenneth Heafield and others, and has the same
license: the GNU Lesser General Public License, version 2.1 or (at your option)
any later version. See [LICENSE](LICENSE). It comes without any warranty.
