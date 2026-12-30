//! Batched pair-HMM forward-backward on a GPU, through `wgpu`: Vulkan, Metal
//! and DX12 natively, and WebGPU in a browser, from the one shader in
//! `shader.wgsl`.
//!
//! The sweep is by anti-diagonals, as in `tkf-align`, and every pair of a
//! batch advances together. What differs is the scaling. `tkf-align` divides
//! each anti-diagonal by its largest entry, which `f64` has the range for and
//! `f32` does not: with a 100-residue domain at the end of a 500-residue
//! sequence, cells on the true alignment lie 89 nats below the largest entry
//! of their diagonal, and `f32` ends at 87. Here each **state of each cell**
//! carries its own power of two instead. That is not the per-cell scaling
//! `tkf-align` rules out, which would need a different real-valued correction
//! for each predecessor: a power of two is an exact correction whatever its
//! size, so the exponents need only be subtracted.
//!
//! WGSL has no `f64`, so results carry `f32` rounding. `tests/` measures it
//! against `tkf-align` rather than assuming it.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod gpu;
mod model;

pub use gpu::{Gpu, Output, Pair, PairResult};
pub use model::Model;
pub use wgpu;

/// Why a batch could not be run.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// No usable GPU, or it refused a device.
    NoDevice(String),
    /// The driver reported an error while running a batch.
    Device(String),
    /// A table's length disagrees with the machine or the alphabet.
    Shape {
        /// Which table.
        what: &'static str,
        /// The length it should have.
        want: usize,
        /// The length it has.
        got: usize,
    },
    /// A probability that is negative or not finite.
    Range {
        /// Which kind of probability.
        what: &'static str,
        /// Its value.
        value: f64,
    },
    /// A residue past the wildcard.
    Residue {
        /// The residue.
        index: usize,
        /// The number of symbols, the wildcard included.
        symbols: usize,
    },
    /// A pair refers to a model that was not given, or the models differ in
    /// more than their numbers.
    Model(usize),
    /// A pair needs a larger buffer than the device allows.
    TooLarge {
        /// The pair's position in the batch.
        pair: usize,
        /// The bytes it needs in one buffer.
        bytes: u64,
        /// The most the device allows.
        limit: u64,
    },
    /// A pair has probability zero, so it has no posteriors.
    Impossible {
        /// The pair's position in the batch.
        pair: usize,
    },
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoDevice(why) => write!(f, "no usable GPU: {why}"),
            Self::Device(why) => write!(f, "the GPU reported an error: {why}"),
            Self::Shape { what, want, got } => {
                write!(f, "{what} should hold {want} values, not {got}")
            }
            Self::Range { what, value } => {
                write!(f, "{what} has probability {value:e}")
            }
            Self::Residue { index, symbols } => {
                write!(f, "residue {index} is outside an alphabet of {symbols}")
            }
            Self::Model(m) => write!(f, "model {m} is missing or differs in shape"),
            Self::TooLarge { pair, bytes, limit } => write!(
                f,
                "pair {pair} needs {bytes} bytes in one buffer and the device allows {limit}"
            ),
            Self::Impossible { pair } => write!(f, "pair {pair} has probability zero"),
        }
    }
}

impl std::error::Error for Error {}
