# kenlm-cli

Command-line tools for [KenLM](https://kheafield.com/code/kenlm/) n-gram language
models in Rust.

```sh
cargo install kenlm-cli
```

GitHub releases have archives with ready-made tools for Linux, macOS and Windows.

| Tool | Purpose |
|---|---|
| `lmplz` | Estimate a model from text |
| `build_binary` | Convert an ARPA file to a binary file |
| `query` | Score text |
| `filter` | Filter a model by vocabulary |
| `interpolate` | Combine models |
| `count_ngrams`, `dump_counts` | Count n-grams and show counts |
| `phrase_table_vocab` | Extract the vocabulary of a phrase table |
| `fragment` | Score sentence fragments |
| `kenlm_benchmark`, `kenlm_profile` | Measure speed |

```sh
lmplz -o 3 <corpus.txt >model.arpa
build_binary trie model.arpa model.bin
echo "this is a sentence ." | query model.bin
```

The names match those of C++ KenLM, so installing both puts the ones that come
first in `PATH` into effect. Run a tool with `--help` for its options.

This package has no library interface. Use [kenlm](https://docs.rs/kenlm) in your
own programs.

## License

LGPL-2.1-or-later, like KenLM itself.
