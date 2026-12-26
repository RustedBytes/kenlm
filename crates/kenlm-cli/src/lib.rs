#![doc = include_str!("../README.md")]

mod commands;

#[doc(hidden)]
pub use commands::*;

#[doc(hidden)]
pub fn init_logging() {
    let _ = env_logger::Builder::from_env(env_logger::Env::default())
        .format_timestamp_secs()
        .try_init();
}
