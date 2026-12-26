# Changelog

All crates of the workspace share one version and follow
[Semantic Versioning](https://semver.org/).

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

[0.2.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.2.0
[0.1.1]: https://github.com/RustedBytes/kenlm/releases/tag/v0.1.1
[0.1.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.1.0
