fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::dump_counts_main(std::env::args()));
}
