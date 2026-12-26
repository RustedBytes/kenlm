fn main() {
    kenlm_cli::init_logging();
    std::process::exit(kenlm_cli::build_binary_main(std::env::args()));
}
