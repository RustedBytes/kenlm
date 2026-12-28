# Changelog

All crates of the workspace share one version and follow
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-28

- The mobile CTC decoder takes SentencePiece and BPE pieces: a label that
  starts with the word delimiter and is longer, such as `▁word` with the
  delimiter `▁`, ends the previous word and starts a new one with the rest of
  the label. Before, such labels were glued to the previous word and the
  language model never saw a word boundary.
- The mobile CTC decoder skips labels whose log probability at a time step is
  below the new `min_label_log_prob` setting (default -10), except the most
  likely one. Trying all 1804 labels of a SentencePiece model for every beam
  was slower than real time; on 300 clips it is now about 500 times faster
  with the same transcripts. `KenlmMobileCtcConfig` has a new last field, so
  C callers must be rebuilt; Kotlin's `CtcConfig` and Swift's
  `KenLMCtcConfig` have a new parameter with that default.

## [0.3.0] - 2026-12-27

- `interpolate` and `linear_interpolate` read the n-grams of KenLM tries. They
  silently left out every n-gram of binary models, so the result held only the
  n-grams of the ARPA models. Hash tables, which hold no words of n-grams, are
  now an error.
- `Model::ngrams` lists the n-grams of KenLM tries with vocabulary strings. It
  returns a `Result`, and fails for hash tables and tries without strings
  instead of returning nothing. `write_arpa`, `filter` and
  `filter_arpa_phrase_multiple` work with tries too; the latter returns a
  `Result`.
- `build_binary` keeps n-grams whose context is missing from pruned ARPA files,
  like C++ KenLM. Binary files could not reach them, so they scored such text
  differently than the ARPA file. The context is added with the probability of
  backing off and a backoff of 0.

## [0.2.0] - 2026-12-26

- The license is LGPL-2.1-or-later, like that of KenLM. Versions 0.1.0 and 0.1.1
  were released under MIT.
- `lmplz` is two to three times faster on computers with several processors. It
  sorts, estimates and writes n-grams with all of them. `--threads` limits them.
- `--help` of all command-line tools describes every option and goes to stdout.
  Errors in options name the option and its valid values. `--version` is new.

## [0.1.1] - 2026-12-26

- `query` adds up the total in double precision. The total and the perplexity
  of large corpora were slightly wrong.
- `query` scores with all processors. `--threads` limits them.
- Scoring with KenLM binary files is faster, and the new `Scorer` keeps its
  buffers between sentences.
- Loading ARPA files is several times faster and needs about a tenth of the
  memory.
- `build_binary` is several times faster and writes hash tables and tries while
  it reads the ARPA file. It needs 20 to 30 times less memory. The new
  `convert_model` does the same for programs.

## [0.1.0] - 2026-12-26

First release, on crates.io and GitHub.

- Load ARPA files and all KenLM binary formats, with memory mapping.
- Write ARPA files, all KenLM binary formats and a cache with a checksum.
- Estimate modified Kneser-Ney, add-k and unsmoothed models from text.
- Filter and linearly interpolate models.
- Python wheels for Python 3.10 and later, archives with the tools, and
  Android libraries.
- Command-line tools `lmplz`, `build_binary`, `query` and others.

[0.4.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.4.0
[0.3.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.3.0
[0.2.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.2.0
[0.1.1]: https://github.com/RustedBytes/kenlm/releases/tag/v0.1.1
[0.1.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.1.0
