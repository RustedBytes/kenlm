# Changelog

All crates of the workspace share one version and follow
[Semantic Versioning](https://semver.org/).

## Unreleased

- `query` adds up the total in double precision. The total and the perplexity
  of large corpora were slightly wrong.
- `query` scores with all processors. `--threads` limits them.
- Scoring with KenLM binary files is faster, and the new `Scorer` keeps its
  buffers between sentences.
- Loading ARPA files and `build_binary` are several times faster and need about
  a tenth of the memory.

## [0.1.0] - 2026-12-26

First release, on crates.io and GitHub.

- Load ARPA files and all KenLM binary formats, with memory mapping.
- Write ARPA files, all KenLM binary formats and a cache with a checksum.
- Estimate modified Kneser-Ney, add-k and unsmoothed models from text.
- Filter and linearly interpolate models.
- Python wheels for Python 3.10 and later, archives with the tools, and
  Android libraries.
- Command-line tools `lmplz`, `build_binary`, `query` and others.

[0.1.0]: https://github.com/RustedBytes/kenlm/releases/tag/v0.1.0
