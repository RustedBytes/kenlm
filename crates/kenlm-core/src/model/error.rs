/// Result with a [`KenlmError`].
pub type Result<T> = std::result::Result<T, KenlmError>;

/// Error of loading or writing a model.
#[derive(Debug, thiserror::Error)]
pub enum KenlmError {
    /// Reading or writing failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The text is not a valid ARPA model.
    #[error("invalid ARPA model at line {line}: {message}")]
    InvalidArpa {
        /// Line number from 1, or 0 if the whole file is concerned.
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// The binary file has another type than the function loads.
    #[error("binary KenLM models are not implemented in the Rust port yet")]
    BinaryNotImplemented,
    /// The binary file has an unknown model type.
    #[error("unrecognized KenLM binary model type {0}")]
    UnknownModelType(u32),
    /// The KenLM binary file is damaged or truncated.
    #[error("invalid KenLM binary header")]
    InvalidBinaryHeader,
    /// The binary format cannot represent or provide what was asked for.
    #[error("unsupported KenLM binary layout: {0}")]
    UnsupportedBinaryLayout(String),
    /// The Cargo feature for this compression is disabled.
    #[error("compressed ARPA extension .{extension} is not enabled in this build")]
    UnsupportedCompressedArpa {
        /// File extension without the dot.
        extension: String,
    },
    /// The Rust cache file is damaged or truncated.
    #[error("invalid Rust KenLM binary cache")]
    InvalidRustBinary,
    /// The model has no words.
    #[error("model contains no 1-gram entries")]
    EmptyModel,
    /// The binary file was written without vocabulary strings.
    #[error("KenLM binary model does not contain vocabulary strings")]
    MissingBinaryVocabulary,
    /// Rest costs need one model for every lower order.
    #[error("REST_LOWER requires {expected} lower-order model(s), got {actual}")]
    RestLowerModelCountMismatch {
        /// Number of models needed.
        expected: usize,
        /// Number of models given.
        actual: usize,
    },
    /// The models for rest costs must have the orders 1, 2 and so on.
    #[error("REST_LOWER lower model {index} must have order {expected}, got {actual}")]
    RestLowerModelOrderMismatch {
        /// Position of the model.
        index: usize,
        /// Order needed at this position.
        expected: usize,
        /// Order of the model given.
        actual: usize,
    },
}
