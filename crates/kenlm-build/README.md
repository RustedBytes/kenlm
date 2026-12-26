# kenlm-build

Counts n-grams and estimates [KenLM](https://kheafield.com/code/kenlm/) language
models from text. This is the library behind `lmplz`.

[kenlm](https://docs.rs/kenlm) re-exports this crate as `kenlm::build` with the
feature `build`.

```rust
use kenlm_build::{
    DiscountConfig, ExternalCountConfig, ExternalEstimateConfig, Smoothing,
    write_arpa_entries_external,
};

fn main() -> Result<(), kenlm_build::EstimateError> {
    let temporary = ExternalCountConfig::new(std::env::temp_dir().join("kenlm"), 1_000_000)
        .with_memory_bytes(64 << 20);
    let mut config = ExternalEstimateConfig::new(2, temporary);
    // Tiny corpora like this one are too small to estimate discounts.
    config.smoothing = Smoothing::ModifiedKneserNeyEstimatedWithFallback {
        fallback: DiscountConfig::default(),
    };

    let corpus = "a small corpus\none sentence per line\n";
    let mut arpa = Vec::new();
    write_arpa_entries_external(corpus.as_bytes(), config, &mut arpa)?;
    assert!(arpa.starts_with(br"\data\"));
    Ok(())
}
```

Kneser-Ney smoothing sorts in temporary files and keeps only the vocabulary and
the sort buffers in memory. The other methods hold all counts in memory.

## License

LGPL-2.1-or-later, like KenLM itself.
