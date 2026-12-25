#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::upper_case_acronyms,
    clippy::useless_conversion,
    clippy::doc_lazy_continuation,
    clippy::doc_overindented_list_items
)]

pub use tbci_core::{corpus, ctm, cvb0, estimator, inspect, linalg, spectral, variational};

#[allow(non_upper_case_globals)]
pub const __version__: &str = env!("CARGO_PKG_VERSION");

pub mod conformance;
pub mod cvb0_ext;
pub mod detm;
pub mod dmr;
pub mod dtm;
pub mod gemm;
pub mod keyatm;
pub mod lightlda;
pub mod mathfun;
pub mod mh;
pub mod model;
pub mod optimize;
pub mod output;
pub mod prodlda;
pub mod sage;
pub mod sampler;
pub mod saveformat;
pub mod scholar;
pub mod slda;
pub mod sts;
pub mod topics_over_time;
pub mod warplda;

#[cfg(feature = "python")]
mod python;
