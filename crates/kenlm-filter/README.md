# kenlm-filter

Removes n-grams that an application cannot need from language models, count files
and phrase tables.

[kenlm](https://docs.rs/kenlm) re-exports this crate as `kenlm::filter` with the
feature `filter`.

```rust,no_run
use kenlm_core::Model;
use kenlm_filter::{FilterConfig, filter_arpa, parse_vocab};

fn main() -> kenlm_core::Result<()> {
    let model = Model::load("model.arpa")?;
    let vocab = parse_vocab("this is a sentence");
    let mut output = std::io::BufWriter::new(std::fs::File::create("small.arpa")?);
    filter_arpa(&model, &vocab, FilterConfig::default(), &mut output)
}
```

## License

LGPL-2.1-or-later, like KenLM itself.
