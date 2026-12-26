fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::benchmark_main(std::env::args()));
}
