/// Options for loading a model.
///
/// ```
/// use kenlm_core::{Config, LoadMethod};
///
/// let config = Config {
///     load_method: LoadMethod::Read,
///     ..Config::default()
/// };
/// ```
#[derive(Clone, Debug)]
pub struct Config {
    /// How to bring a KenLM binary file into memory.
    pub load_method: LoadMethod,
    /// Accepted for compatibility with KenLM. It has no effect.
    pub show_progress: bool,
    /// Accepted for compatibility with KenLM. It has no effect.
    pub arpa_complain: ArpaLoadComplain,
    /// Log10 probability of unknown words if an ARPA model has no `<unk>`.
    /// Defaults to -100.
    pub unknown_missing_logprob: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            load_method: LoadMethod::PopulateOrRead,
            show_progress: true,
            arpa_complain: ArpaLoadComplain::All,
            unknown_missing_logprob: -100.0,
        }
    }
}

/// How to bring a KenLM binary file into memory.
///
/// Mapped files are shared between processes. They must not be modified or
/// truncated while a model uses them; replace them by renaming a new file over
/// the old one, as the writers of this crate do.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoadMethod {
    /// Map the file and read pages when they are first used.
    Lazy,
    /// Map the file and read all of it up front where the system supports that.
    PopulateOrLazy,
    /// Like [`PopulateOrLazy`](Self::PopulateOrLazy) on Linux, like
    /// [`Read`](Self::Read) elsewhere. This is the default.
    PopulateOrRead,
    /// Copy the file into memory.
    Read,
    /// Currently the same as [`Read`](Self::Read).
    ParallelRead,
}

/// When to complain about loading slow ARPA files. It has no effect.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArpaLoadComplain {
    /// Always.
    All,
    /// Only for large files.
    Expensive,
    /// Never.
    None,
}
