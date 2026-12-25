//! Model save/load plumbing: the per-model tag table and the generic
//! `write_state`/`read_state` wrappers over `crate::saveformat`.
//!
//! Save-file header (8 bytes prepended before the bincode payload):
//!   bytes 0..6  : b"TOPICA"   (magic, 6 bytes)
//!   byte  6     : format version u8 = 1
//!   byte  7     : model tag u8 (see MODEL_TAG_* constants below)
//!   bytes 8..   : bincode payload

use super::error::io_err;
use pyo3::exceptions::PyValueError;
use pyo3::PyResult;

// One tag per concrete model type that calls write_state / read_state.
pub(crate) const MODEL_TAG_LDA: u8 = 1;
pub(crate) const MODEL_TAG_DMR: u8 = 2;
pub(crate) const MODEL_TAG_SAGE: u8 = 4;
pub(crate) const MODEL_TAG_CTM: u8 = 5;
pub(crate) const MODEL_TAG_STM: u8 = 6;
pub(crate) const MODEL_TAG_STS: u8 = 7;
pub(crate) const MODEL_TAG_DTM: u8 = 9;
pub(crate) const MODEL_TAG_SLDA: u8 = 10;
pub(crate) const MODEL_TAG_KEYATM: u8 = 19;
pub(crate) const MODEL_TAG_DETM: u8 = 26;
pub(crate) const MODEL_TAG_SCHOLAR: u8 = 41;
pub(crate) const MODEL_TAG_TOPICS_OVER_TIME: u8 = 51;

pub(crate) fn model_tag_name(tag: u8) -> &'static str {
    match tag {
        MODEL_TAG_LDA => "LDA",
        MODEL_TAG_DMR => "DMR",
        MODEL_TAG_SAGE => "SAGE",
        MODEL_TAG_CTM => "CTM",
        MODEL_TAG_STM => "STM",
        MODEL_TAG_STS => "STS",
        MODEL_TAG_DTM => "DTM",
        MODEL_TAG_SLDA => "SupervisedLDA",
        MODEL_TAG_KEYATM => "KeyATM",
        MODEL_TAG_DETM => "DETM",
        MODEL_TAG_SCHOLAR => "Scholar",
        MODEL_TAG_TOPICS_OVER_TIME => "TopicsOverTime",
        _ => "unknown",
    }
}

pub(crate) fn write_state<S: serde::Serialize>(
    path: &str,
    model_tag: u8,
    state: &S,
) -> PyResult<()> {
    let buf = crate::saveformat::encode_state(model_tag, state).map_err(PyValueError::new_err)?;
    std::fs::write(path, buf).map_err(io_err)
}

pub(crate) fn read_state<S: serde::de::DeserializeOwned>(
    path: &str,
    expected_tag: u8,
) -> PyResult<S> {
    let bytes = std::fs::read(path).map_err(io_err)?;
    crate::saveformat::decode_state(&bytes, expected_tag, model_tag_name)
        .map_err(PyValueError::new_err)
}

pub(crate) fn peek_model_tag(path: &str) -> PyResult<u8> {
    let bytes = std::fs::read(path).map_err(io_err)?;
    crate::saveformat::peek_tag(&bytes).map_err(PyValueError::new_err)
}
