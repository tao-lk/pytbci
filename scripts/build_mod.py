import json, re, sys

SRC = r"F:\topica-main\src\python\mod.rs"
DST = r"F:\pytbci\src\python\mod.rs"
IDX = r"F:\pytbci\scripts\_mod_items.json"

TARGET_CLASSES = ["LDA", "DMR", "SAGE", "CTM", "STM", "STS", "DTM", "SupervisedLDA", "KeyATM"]
SEED_FREE = [
    "dmr_legacy_alpha", "nan", "default_gaussian_prior", "default_variational",
    "default_false", "default_concentration_max", "default_slda_inference",
    "default_pseudo_doc_prior", "default_num_threads",
    "tokenize", "tokenize_many", "window_cooccurrence",
    "inspect_frex_scores", "inspect_lift_scores", "inspect_score_scores",
    "inspect_exclusivity", "inspect_semantic_coherence", "_sts_poisson_lasso",
    "inspect_residual_dispersion",
]
FORBIDDEN = set("""
LabeledLDA LabeledState HDP HdpState PT PtState GSDMM GsdmmState SeededLDA SeededState
FASTopic FastopicState
gSDMM gsdmm_reject_threads gsdmm_fit_warnings parse_reducer parse_clusterer
parse_graph_params parse_umap_params emit_cluster_diagnostics experimental_env_truthy
experimental_enabled require_experimental set_experimental experimental_is_enabled
EXPERIMENTAL_ENABLED EXPERIMENTAL_INIT _hdbscan_labels_debug project thread_tm_fit
_thread_sequential_log_ml seeded_prior_legacy_default
seeded_match_legacy_default tests
""".split())

HEADER = r'''//! PyO3 bindings for the retained topic-model classes and shared helpers.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};

use crate::cvb0_ext::Cvb0ToModel;
use crate::dmr;
use crate::dtm;
use crate::keyatm;
use crate::prodlda;
use crate::sage;
use crate::slda;
use crate::variational::LogisticNormalModel;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_pcg::Pcg64Mcg;
use rayon::prelude::*;
use regex::Regex;

use crate::corpus;
use crate::model::TopicModel;
use crate::{ctm, cvb0, lightlda, optimize, output, sampler, spectral, sts, warplda};

mod arrays;
mod detm;
mod error;
#[path = "corpus.rs"]
mod py_corpus;
mod save;
mod scholar;
mod topics_over_time;
use arrays::*;
use detm::DETM;
use error::*;
use py_corpus::Corpus;
use save::*;
use scholar::Scholar;
use topics_over_time::TopicsOverTime;

'''

FOOTER = r'''
#[pymodule]
fn _tbci(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LDA>()?;
    m.add_class::<DMR>()?;
    m.add_class::<SAGE>()?;
    m.add_class::<CTM>()?;
    m.add_class::<STM>()?;
    m.add_class::<STS>()?;
    m.add_class::<DTM>()?;
    m.add_class::<SupervisedLDA>()?;
    m.add_class::<KeyATM>()?;
    m.add_class::<Scholar>()?;
    m.add_class::<TopicsOverTime>()?;
    m.add_class::<DETM>()?;
    m.add_class::<Corpus>()?;
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize_many, m)?)?;
    m.add_function(wrap_pyfunction!(window_cooccurrence, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_frex_scores, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_lift_scores, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_score_scores, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_exclusivity, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_semantic_coherence, m)?)?;
    m.add_function(wrap_pyfunction!(_sts_poisson_lasso, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_residual_dispersion, m)?)?;
    m.add("DEFAULT_TOKEN_REGEX", corpus::DEFAULT_TOKEN_REGEX)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
'''


def strip_code(s):
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith("//", i):
            j = s.find("\n", i)
            if j == -1:
                break
            i = j
            continue
        if s.startswith("/*", i):
            j = s.find("*/", i + 2)
            i = n if j == -1 else j + 2
            continue
        ch = s[i]
        if ch == '"':
            j = i + 1
            while j < n and s[j] != '"':
                if s[j] == "\\":
                    j += 1
                j += 1
            i = j + 1
            continue
        if ch == "'":
            m = re.match(r"'(\\u\{[0-9a-fA-F]+\}|\\.|[^'\\])'", s[i:])
            if m:
                i += m.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def main():
    data = json.load(open(IDX, encoding="utf-8"))
    lines = open(SRC, encoding="utf-8").read().splitlines()
    items = [it for it in data["items"] if it["kind"] != "use"]
    by_name = {}
    for it in items:
        by_name.setdefault(it["name"], []).append(it)
    texts = {}
    for k, it in enumerate(items):
        texts[k] = "\n".join(lines[it["start"] - 1:it["end"]])
    tokens = {k: set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", strip_code(texts[k]))) for k in range(len(items))}

    selected = set()
    conflicts = set()
    queue = []
    for it in items:
        if it["kind"] == "mod":
            continue
        if it["name"] in TARGET_CLASSES and it["kind"] in ("struct", "impl"):
            queue.append(id(it))
    for nm in SEED_FREE:
        for it in by_name.get(nm, []):
            if it["kind"] == "fn":
                queue.append(id(it))
    id2it = {id(it): it for it in items}
    id2k = {id(it): k for k, it in enumerate(items)}
    while queue:
        iid = queue.pop()
        if iid in selected:
            continue
        it = id2it[iid]
        selected.add(iid)
        k = id2k[iid]
        for t in tokens[k]:
            if t in FORBIDDEN:
                conflicts.add((it["name"], t))
                continue
            for dep in by_name.get(t, []):
                if dep["kind"] == "mod":
                    continue
                if id(dep) not in selected:
                    queue.append(id(dep))
    print("selected", len(selected))
    print("conflicts", sorted(conflicts))
    sel_items = sorted([id2it[i] for i in selected], key=lambda x: x["start"])
    # drop forbidden names if any slipped in as seeds? none
    kept = [it for it in sel_items if it["name"] not in FORBIDDEN]
    body = "\n\n".join(texts[id2k[id(it)]] for it in kept)
    body = body.replace("topica_core::", "crate::")
    body = body.replace('module = "topica"', 'module = "tbci"')
    body = body.replace('import_bound("topica")', 'import_bound("tbci")')
    helpers = ""
    for hp in (r"F:\pytbci\scripts\_coh_mod.rs", r"F:\pytbci\scripts\_hdp_mod.rs"):
        helpers += open(hp, encoding="utf-8").read() + "\n"
    out = HEADER + helpers + body + "\n" + FOOTER
    open(DST, "w", encoding="utf-8", newline="\n").write(out)
    print("wrote", len(out), "bytes", len(kept), "items")
    names = [it["name"] for it in kept]
    print("names:", " ".join(names))


if __name__ == "__main__":
    main()