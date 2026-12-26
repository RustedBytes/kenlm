fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::query_main(std::env::args()));
}
