# kenlm-core

Loads, scores and writes [KenLM](https://kheafield.com/code/kenlm/) n-gram
language models: ARPA files and all KenLM binary formats.

Most programs should depend on [kenlm](https://docs.rs/kenlm), which re-exports
this crate and can train, filter and combine models, too.

```rust,no_run
fn main() -> kenlm_core::Result<()> {
    let model = kenlm_core::Model::load("model.arpa")?;
    println!("{}", model.score_sentence("this is a sentence .", true, true));
    Ok(())
}
```

Compressed ARPA files need the features `gzip`, `bzip2`, `xz` and `zstd`. The
default feature `compression` enables all of them.

## License

LGPL-2.1-or-later, like KenLM itself.
