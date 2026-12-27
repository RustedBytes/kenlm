# kenlm-interpolate

Combines n-gram language models and tunes their weights on held-out text. It also
reads and writes KenLM intermediate files.

[kenlm](https://docs.rs/kenlm) re-exports this crate as `kenlm::interpolate` with
the feature `interpolate`.

```rust,no_run
use kenlm_core::Model;
use kenlm_interpolate::{linear_interpolate, tune_weights_from_heldout};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let models = [Model::load("news.arpa")?, Model::load("speech.arpa")?];
    let weights = tune_weights_from_heldout(&models, ["a held-out sentence"])?;
    let entries = linear_interpolate(&models, &weights)?;

    let mut output = std::io::BufWriter::new(std::fs::File::create("mixed.arpa")?);
    kenlm_core::write_arpa_entries(models[0].order(), &entries, &mut output)?;
    Ok(())
}
```

The interpolation is linear: it averages probabilities. The `interpolate` tool of
C++ KenLM is log-linear, so its models differ.

Models may come from ARPA files, Rust caches or KenLM tries with vocabulary
strings, which `build_binary` writes by default. KenLM hash tables (`probing`)
hold hashes instead of the words of n-grams, so they cannot be interpolated.

## License

LGPL-2.1-or-later, like KenLM itself.
