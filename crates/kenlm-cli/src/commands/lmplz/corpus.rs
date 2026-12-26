use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};

use kenlm_build::{CountError, EstimateError, ExternalEstimateConfig};
use kenlm_core::NGramEntry;

use super::args::LmplzArgs;
use crate::commands::lua_filter::{LuaFilterReader, LuaTextFilter};
use crate::commands::tabular::TabularDirCorpusReader;

#[derive(Clone, Copy, Debug)]
pub(super) enum CorpusSource<'a> {
    Text(&'a str),
    TabularDir { path: &'a str, field: &'a str },
    Stdin,
}

impl<'a> CorpusSource<'a> {
    pub(super) fn from_args(args: &'a LmplzArgs) -> Self {
        match (&args.input.text, &args.input.text_dir) {
            (Some(path), _) => Self::Text(path),
            (None, Some(path)) => Self::TabularDir {
                path,
                field: args.input.text_field.as_deref().unwrap_or_default(),
            },
            (None, None) => Self::Stdin,
        }
    }

    pub(super) fn open(self) -> io::Result<Box<dyn BufRead>> {
        Ok(match self {
            Self::Text(path) => Box::new(BufReader::new(File::open(path)?)),
            Self::TabularDir { path, field } => Box::new(
                TabularDirCorpusReader::open(path, field)
                    .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))?,
            ),
            Self::Stdin => Box::new(io::stdin().lock()),
        })
    }
}

pub(super) fn io_error(error: io::Error) -> EstimateError {
    CountError::from(error).into()
}

pub(super) fn estimate_entries(
    corpus: Box<dyn BufRead>,
    config: ExternalEstimateConfig,
    filter: Option<&mut LuaTextFilter>,
) -> Result<Vec<NGramEntry>, EstimateError> {
    match filter {
        Some(filter) => kenlm_build::estimate_arpa_entries_external(
            LuaFilterReader::new(corpus, filter),
            config,
        ),
        None => kenlm_build::estimate_arpa_entries_external(corpus, config),
    }
}

pub(super) fn stream_arpa<W: Write>(
    corpus: Box<dyn BufRead>,
    config: ExternalEstimateConfig,
    filter: Option<&mut LuaTextFilter>,
    writer: &mut W,
) -> Result<(), EstimateError> {
    match filter {
        Some(filter) => kenlm_build::write_arpa_entries_external(
            LuaFilterReader::new(corpus, filter),
            config,
            writer,
        ),
        None => kenlm_build::write_arpa_entries_external(corpus, config, writer),
    }
}
