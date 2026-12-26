use std::error::Error;
use std::fmt;
use std::io::{self};

use kenlm_core::KenlmError;

/// Error of counting n-grams.
#[derive(Debug)]
pub enum CountError {
    /// Reading the corpus or using temporary files failed.
    Io(io::Error),
    /// The corpus contains a reserved word.
    SpecialSymbol {
        /// Line number from 1.
        line: usize,
        /// The reserved word.
        symbol: String,
    },
    /// [`request_shutdown`](crate::request_shutdown) was called.
    Interrupted,
}

impl fmt::Display for CountError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CountError::Io(error) => write!(formatter, "{error}"),
            CountError::SpecialSymbol { line, symbol } => write!(
                formatter,
                "corpus line {line} contains reserved special symbol {symbol}; use skip-symbols handling to ignore it"
            ),
            CountError::Interrupted => write!(formatter, "operation interrupted"),
        }
    }
}

impl Error for CountError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            CountError::Io(error) => Some(error),
            CountError::SpecialSymbol { .. } => None,
            CountError::Interrupted => None,
        }
    }
}

impl From<io::Error> for CountError {
    fn from(error: io::Error) -> Self {
        CountError::Io(error)
    }
}

/// Error of estimating a model from counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BuildError {
    /// The constant for add-k smoothing is not positive.
    InvalidAddK {
        /// The value given.
        k: f64,
    },
    /// A discount is negative or not finite.
    InvalidDiscount {
        /// The value given.
        discount: f64,
    },
    /// Pruning needs a positive order.
    InvalidPruneThreshold {
        /// The order given.
        order: usize,
    },
    /// A higher order has a lower pruning threshold.
    DecreasingPruneThreshold {
        /// The lower order.
        previous_order: usize,
        /// Threshold of the lower order.
        previous: u64,
        /// The higher order.
        order: usize,
        /// Threshold of the higher order.
        threshold: u64,
    },
    /// There are more pruning thresholds than orders.
    TooManyPruneThresholds {
        /// The order of the model.
        order: usize,
        /// Number of thresholds given.
        provided: usize,
    },
    /// The corpus is too small or too regular to estimate discounts.
    DiscountEstimationUnavailable {
        /// The order concerned.
        order: usize,
    },
    /// There is nothing to estimate a model from.
    EmptyCounts,
    /// Using temporary files failed.
    Io {
        /// Kind of the error.
        kind: io::ErrorKind,
    },
}

impl fmt::Display for BuildError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::InvalidAddK { k } => {
                write!(
                    formatter,
                    "add-k smoothing value must be finite and positive, got {k}"
                )
            }
            BuildError::InvalidDiscount { discount } => {
                write!(
                    formatter,
                    "discount values must be finite and non-negative, got {discount}"
                )
            }
            BuildError::InvalidPruneThreshold { order } => {
                write!(
                    formatter,
                    "pruning thresholds require a positive model order, got {order}"
                )
            }
            BuildError::DecreasingPruneThreshold {
                previous_order,
                previous,
                order,
                threshold,
            } => {
                write!(
                    formatter,
                    "pruning thresholds must be non-decreasing as order increases: order {previous_order} has {previous}, order {order} has {threshold}"
                )
            }
            BuildError::TooManyPruneThresholds { order, provided } => {
                write!(
                    formatter,
                    "too many pruning thresholds for order {order}: got {provided}"
                )
            }
            BuildError::DiscountEstimationUnavailable { order } => {
                write!(
                    formatter,
                    "cannot estimate Chen-Goodman discounts for order {order}: need positive n1, n2, and n3 count-of-counts"
                )
            }
            BuildError::Io { kind } => write!(formatter, "I/O error: {kind}"),
            BuildError::EmptyCounts => write!(formatter, "cannot estimate an empty model"),
        }
    }
}

impl Error for BuildError {}

/// Error of estimating a model from a corpus.
#[derive(Debug)]
pub enum EstimateError {
    /// Counting or writing failed.
    Count(CountError),
    /// Estimating failed.
    Build(BuildError),
}

impl fmt::Display for EstimateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EstimateError::Count(error) => write!(formatter, "{error}"),
            EstimateError::Build(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for EstimateError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            EstimateError::Count(error) => Some(error),
            EstimateError::Build(error) => Some(error),
        }
    }
}

impl From<CountError> for EstimateError {
    fn from(error: CountError) -> Self {
        EstimateError::Count(error)
    }
}

impl From<BuildError> for EstimateError {
    fn from(error: BuildError) -> Self {
        EstimateError::Build(error)
    }
}

pub(crate) fn core_write_error(error: KenlmError) -> EstimateError {
    match error {
        KenlmError::Io(error) => EstimateError::Count(CountError::Io(error)),
        other => EstimateError::Count(CountError::Io(io::Error::other(other.to_string()))),
    }
}
