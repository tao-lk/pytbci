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

pub mod author_topic;
pub mod btm;
pub mod mtm;
pub mod rolling_lda;
pub mod neural_ext;
pub mod bertopic;
pub mod cluster;
pub mod conformance;
pub mod cvb0_ext;
pub mod detm;
pub mod disclda;
pub mod dmr;
pub mod dtm;
pub mod etm;
pub mod etm_vae;
pub mod factorial_lda;
pub mod fastopic;
pub mod gaussian_lda;
pub mod gemm;
pub mod gsdmm;
pub mod guided_nmf;
pub mod hdbscan;
pub mod hdp;
pub mod infoctm;
pub mod keyatm;
pub mod keynmf;
pub mod knn;
pub mod labeled;
pub mod lightlda;
pub mod mathfun;
pub mod mg_lda;
pub mod mh;
pub mod model;
pub mod nmf;
pub mod online_lda;
pub mod optimize;
pub mod output;
pub mod pa;
pub mod pltm;
pub mod prodlda;
pub mod pt;
pub mod reduce;
pub mod represent;
pub mod rtm;
pub mod sage;
pub mod sampler;
pub mod saveformat;
pub mod scholar;
pub mod seeded;
pub mod semantic_signal_separation;
pub mod sits;
pub mod slda;
pub mod sts;
pub mod tlda;
pub mod top2vec;
pub mod topical_ngrams;
pub mod topics_over_time;
pub mod umap;
pub mod warplda;

#[cfg(feature = "python")]
mod python;

