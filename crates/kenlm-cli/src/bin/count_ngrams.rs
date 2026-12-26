fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::count_ngrams_main(std::env::args()));
}
