fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::phrase_table_vocab_main(std::env::args()));
}
