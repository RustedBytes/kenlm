use std::fs::File;
use std::io::{self, Write};

use kenlm_build::Smoothing;

use super::args::{ExitStatus, LmplzArgs, fail};

pub(super) fn create_arpa(program: &str, path: &str) -> Result<File, ExitStatus> {
    File::create(path)
        .map_err(|err| fail(program, 1, format!("failed to create ARPA {path}: {err}")))
}

pub(super) fn write_header<W: Write>(
    writer: &mut W,
    args: &LmplzArgs,
    smoothing: Smoothing,
) -> io::Result<()> {
    if args.verbose_header {
        writeln!(writer, "# Rust KenLM lmplz")?;
        writeln!(writer, "# order: {}", args.order)?;
        writeln!(writer, "# smoothing: {}", smoothing_name(smoothing))?;
    }
    Ok(())
}

pub(super) fn smoothing_name(smoothing: Smoothing) -> &'static str {
    match smoothing {
        Smoothing::Mle => "mle",
        Smoothing::AddK { .. } => "add-k",
        Smoothing::ModifiedKneserNey { .. } => "modified-kneser-ney",
        Smoothing::ModifiedKneserNeyEstimated => "modified-kneser-ney-estimated",
        Smoothing::ModifiedKneserNeyEstimatedWithFallback { .. } => {
            "modified-kneser-ney-estimated-with-fallback"
        }
    }
}
