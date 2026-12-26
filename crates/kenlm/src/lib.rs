//! [KenLM](https://kheafield.com/code/kenlm/) n-gram language models in Rust.
//!
//! [`Model`] loads ARPA files and all KenLM binary formats and scores text
//! with them:
//!
//! ```
//! use kenlm::Model;
//!
//! let arpa = "\\data\\
//! ngram 1=5
//! ngram 2=2
//!
//! \\1-grams:
//! -2.0\t<unk>
//! 0\t<s>\t-0.5
//! -1.0\t</s>
//! -0.9\thello\t-0.3
//! -0.9\tworld
//!
//! \\2-grams:
//! -0.2\t<s> hello
//! -0.1\thello world
//!
//! \\end\\
//! ";
//! let model = Model::from_arpa_reader(arpa.as_bytes())?;
//!
//! // -0.2 for "<s> hello", -0.1 for "hello world" and -1.0 for "</s>".
//! let score = model.score_sentence("hello world", true, true);
//! assert!((score - -1.3).abs() < 1e-6);
//!
//! let scores = model.full_scores("hello there", true, false);
//! assert_eq!(scores[0].ngram_length, 2);
//! assert!(scores[1].oov);
//! # Ok::<_, kenlm::KenlmError>(())
//! ```
//!
//! # Where to look
//!
//! - Load a file: [`Model::load`], or [`Model::load_with_config`] to choose
//!   between memory mapping and reading.
//! - Score sentences: [`Model::score_sentence`], [`Model::full_scores`] and
//!   [`Model::perplexity`].
//! - Score word by word in a decoder: [`Model::score`] with a [`State`].
//! - Convert ARPA files to binary files: [`Model::write_kenlm_probing_binary`]
//!   for speed or [`Model::write_kenlm_trie_binary`] for size.
//! - Inspect binary files: [`mod@format`].
#![cfg_attr(feature = "build", doc = "- Train models: [`build`].")]
#![cfg_attr(feature = "filter", doc = "- Filter models: [`filter`].")]
#![cfg_attr(feature = "interpolate", doc = "- Combine models: [`interpolate`].")]
//!
//! # Conventions
//!
//! Scores are base 10 logarithms. Only ASCII whitespace and NUL separate words,
//! see [`split_tokens`]. Text must be normalized like the training corpus.
//!
//! # Cargo features
//!
//! - `compression` (default): read ARPA files compressed with `gzip`, `bzip2`,
//!   `xz` or `zstd`. Each is a feature, too.
//! - `build`: train models from text.
//! - `filter`: filter models by vocabulary.
//! - `interpolate`: combine models.
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

#[doc(inline)]
pub use kenlm_core::{
    ArpaLoadComplain, Config, FullScore, KenlmError, LoadMethod, Model, NGramEntry, Result, State,
    Vocabulary, format, is_token_separator, split_tokens, write_arpa_entries,
};

#[cfg(feature = "build")]
#[doc(inline)]
pub use kenlm_build as build;
#[cfg(feature = "filter")]
#[doc(inline)]
pub use kenlm_filter as filter;
#[cfg(feature = "interpolate")]
#[doc(inline)]
pub use kenlm_interpolate as interpolate;

#[cfg(all(doctest, feature = "build"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;
