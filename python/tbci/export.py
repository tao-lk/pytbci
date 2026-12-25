"""Unified, dependency-light export of fitted topic-model results.

The module writes plain CSV and JSON through the standard library so exporting
works in every supported Python version without pandas, openpyxl or matplotlib.
Arrays keep full precision in an optional NPZ bundle because CSV rounding should
not corrupt downstream numerical work.
"""

from __future__ import annotations

import csv
import json
import os
import time

import numpy as np


def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)


def _write_rows(path, header, rows):
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _topic_names(model):
    names = getattr(model, "topic_names", None)
    k = int(getattr(model, "num_topics", 0) or 0)
    if names is None or len(names) != k:
        names = [f"topic_{i}" for i in range(k)]
    return [str(x) for x in names]


def _doc_names(model, n_docs):
    names = getattr(model, "doc_names", None)
    if names is None or len(names) != n_docs:
        names = [f"doc_{i}" for i in range(n_docs)]
    return [str(x) for x in names]


def _vocabulary(model, n_words):
    vocab = getattr(model, "vocabulary", None)
    if vocab is None:
        return [f"term_{i}" for i in range(n_words)]
    return [str(x) for x in vocab]


def _topic_word_matrix(model):
    raw = getattr(model, "topic_word", None)
    if callable(raw):
        num_times = int(getattr(model, "num_times", 0) or 0)
        if num_times > 0:
            stack = np.stack(
                [np.asarray(raw(t), dtype=np.float64) for t in range(num_times)],
                axis=0,
            )
            return stack.mean(axis=0)
        beta = getattr(model, "beta_over_time", None)
        if beta is not None:
            return np.asarray(beta, dtype=np.float64).mean(axis=0)
        raise TypeError(
            "%s exposes topic_word as a method and no time range"
            % type(model).__name__
        )
    phi = np.asarray(raw, dtype=np.float64)
    if phi.ndim == 3:
        marginal = getattr(model, "topic_word_marginal", None)
        phi = np.asarray(marginal, dtype=np.float64) if marginal is not None else phi.mean(axis=1)
    return phi


def _safe_getattr(model, name, default=None):
    try:
        return getattr(model, name, default)
    except Exception:
        return default


def _safe_array(value):
    try:
        arr = np.asarray(value)
    except Exception:
        return None
    if arr.dtype.kind not in "biufc":
        return None
    return arr


def export_topic_word(model, path, *, long=True):
    """Write the topic-word matrix as one tidy long table or a wide matrix."""
    phi = _topic_word_matrix(model)
    vocab = _vocabulary(model, phi.shape[1])
    names = _topic_names(model)
    if long:
        rows = []
        for t in range(phi.shape[0]):
            order = np.argsort(-phi[t], kind="stable")
            rank = 1
            for j in order:
                rows.append((t, names[t], vocab[j], f"{phi[t, j]:.12g}", rank))
                rank += 1
        return _write_rows(
            path, ["topic", "topic_name", "term", "prob", "rank"], rows
        )
    rows = []
    for t in range(phi.shape[0]):
        rows.append([t, names[t]] + [f"{v:.12g}" for v in phi[t]])
    return _write_rows(path, ["topic", "topic_name"] + vocab, rows)


def export_doc_topic(model, path, *, doc_meta=None):
    """Write the document-topic matrix, one row per document."""
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    doc_ids = _doc_names(model, theta.shape[0])
    names = _topic_names(model)
    meta_cols = []
    meta_values = {}
    if doc_meta is not None:
        if isinstance(doc_meta, dict):
            for key, values in doc_meta.items():
                seq = list(values)
                if len(seq) == theta.shape[0]:
                    meta_cols.append(str(key))
                    meta_values[str(key)] = seq
        elif isinstance(doc_meta, (list, tuple)) and len(doc_meta) == theta.shape[0]:
            for row in doc_meta:
                if isinstance(row, dict):
                    for key in row:
                        if key not in meta_cols:
                            meta_cols.append(str(key))
            for key in meta_cols:
                meta_values[key] = [
                    row.get(key, "") if isinstance(row, dict) else ""
                    for row in doc_meta
                ]
    if "doc_id" in meta_values:
        doc_ids = [str(x) for x in meta_values.pop("doc_id")]
        meta_cols = [col for col in meta_cols if col != "doc_id"]
    header = ["doc_id"] + meta_cols + [f"topic_{i}" for i in range(theta.shape[1])]
    rows = []
    for i in range(theta.shape[0]):
        row = [doc_ids[i]]
        row.extend(meta_values[key][i] for key in meta_cols)
        row.extend(f"{v:.12g}" for v in theta[i])
        rows.append(row)
    return _write_rows(path, header, rows)


def export_top_words(model, path, *, n=20):
    """Write each topic's highest-probability words with weights."""
    phi = _topic_word_matrix(model)
    vocab = _vocabulary(model, phi.shape[1])
    names = _topic_names(model)
    rows = []
    for t in range(phi.shape[0]):
        order = np.argsort(-phi[t], kind="stable")[: int(n)]
        for rank, j in enumerate(order, start=1):
            rows.append((t, names[t], rank, vocab[j], f"{phi[t, j]:.12g}"))
    return _write_rows(
        path, ["topic", "topic_name", "rank", "term", "prob"], rows
    )


def export_topic_summary(model, path, *, topn=8):
    """Write per-topic prevalence, entropy and leading terms."""
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    phi = _topic_word_matrix(model)
    vocab = _vocabulary(model, phi.shape[1])
    names = _topic_names(model)
    rows = []
    for t in range(phi.shape[0]):
        p = np.clip(phi[t], 1e-300, None)
        p = p / p.sum()
        entropy = float(-(p * np.log(p)).sum())
        order = np.argsort(-phi[t], kind="stable")[: int(topn)]
        top = " ".join(vocab[j] for j in order)
        rows.append((
            t, names[t], f"{float(theta[:, t].mean()):.12g}",
            f"{entropy:.12g}", f"{float(phi[t].max()):.12g}", top,
        ))
    return _write_rows(
        path,
        ["topic", "topic_name", "prevalence", "entropy", "top_prob", "top_terms"],
        rows,
    )


def _write_named_vector(path, names, values):
    rows = []
    for i, value in enumerate(values):
        label = names[i] if names is not None and i < len(names) else f"term_{i}"
        if isinstance(value, (int, float, np.floating, np.integer)):
            rows.append((label, f"{float(value):.12g}"))
        else:
            rows.append((label, str(value)))
    return _write_rows(path, ["name", "value"], rows)


def _write_matrix_csv(path, matrix, row_names=None, col_names=None):
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        return _write_named_vector(path, row_names, arr)
    if arr.ndim != 2:
        return None
    cols = list(col_names) if col_names is not None else [
        f"col_{j}" for j in range(arr.shape[1])
    ]
    if len(cols) != arr.shape[1]:
        cols = [f"col_{j}" for j in range(arr.shape[1])]
    rows = []
    for i in range(arr.shape[0]):
        label = row_names[i] if row_names is not None and i < len(row_names) else f"row_{i}"
        rows.append([label] + [f"{v:.12g}" for v in arr[i]])
    return _write_rows(path, ["name"] + [str(c) for c in cols], rows)


def _feature_names(model, length):
    names = getattr(model, "feature_names", None)
    if names is not None and len(names) == length:
        return [str(x) for x in names]
    return [f"feature_{i}" for i in range(length)]


def _export_model_specific(model, out_dir, prefix, files):
    """Export structured model-specific outputs when the fitted model exposes them."""
    name = type(model).__name__
    topic_names = _topic_names(model)

    def add_matrix(key, matrix, row_names=None, col_names=None):
        arr = _safe_array(matrix)
        if arr is None:
            return
        if arr.ndim == 3:
            path = os.path.join(out_dir, f"{prefix}{key}.npz")
            _ensure_parent(path)
            np.savez_compressed(path, value=arr.astype(np.float64))
            files[key] = path
            return
        path = os.path.join(out_dir, f"{prefix}{key}.csv")
        written = _write_matrix_csv(
            path, arr,
            row_names if row_names is not None else topic_names,
            col_names,
        )
        if written:
            files[key] = written

    if name in ("DMR", "GDMR"):
        fe = _safe_array(getattr(model, "feature_effects", None))
        if fe is not None:
            fnames = _feature_names(model, fe.shape[1])
            add_matrix("feature_effects", fe, topic_names, fnames)
            se = _safe_array(getattr(model, "feature_effect_se", None))
            if se is not None:
                add_matrix("feature_effect_se", se, topic_names, fnames)
        if name == "GDMR":
            try:
                meta_range = list(getattr(model, "metadata_range", []) or [])
                dims = len(meta_range)
                if dims == 1:
                    lo, hi = meta_range[0]
                    grid = np.linspace(float(lo), float(hi), 25)
                    tdf = model.tdf_linspace(float(lo), float(hi), 25)
                    add_matrix(
                        "metadata_response", np.asarray(tdf, dtype=np.float64),
                        topic_names, [f"{float(g):.4g}" for g in grid],
                    )
                elif dims > 1:
                    mids = [float(lo + hi) / 2.0 for lo, hi in meta_range]
                    for d, (lo, hi) in enumerate(meta_range):
                        grid = np.linspace(float(lo), float(hi), 25)
                        pts = np.tile(np.asarray(mids, dtype=np.float64), (len(grid), 1))
                        pts[:, d] = grid
                        tdf = model.tdf(pts)
                        add_matrix(
                            f"metadata_response_{d}", np.asarray(tdf, dtype=np.float64).T,
                            topic_names, [f"{float(g):.4g}" for g in grid],
                        )
            except Exception:
                pass

    if name == "CTM":
        add_matrix("topic_correlation", getattr(model, "topic_correlation", None),
                   topic_names, topic_names)

    if name in ("STM", "STS"):
        pe = _safe_array(getattr(model, "prevalence_effects", None))
        if pe is not None and pe.ndim == 2:
            fnames = _feature_names(model, pe.shape[0])
            cols = topic_names[: pe.shape[1]]
            if len(cols) != pe.shape[1]:
                cols = [f"topic_{j}" for j in range(pe.shape[1])]
            add_matrix("prevalence_effects", pe, fnames, cols)
    if name == "STS":
        sent = _safe_array(getattr(model, "sentiment", None))
        if sent is not None:
            add_matrix("sentiment", sent,
                       _doc_names(model, sent.shape[0]),
                       topic_names if sent.ndim == 2 else None)
        se = _safe_array(getattr(model, "sentiment_effects", None))
        if se is not None and se.ndim == 2:
            fnames = _feature_names(model, se.shape[0])
            cols = topic_names if len(topic_names) == se.shape[1] else None
            add_matrix("sentiment_effects", se, fnames, cols)
    if name == "KeyATM":
        kr = _safe_array(_safe_getattr(model, "keyword_rate"))
        if kr is not None:
            add_matrix("keyword_rate", kr, topic_names, None)
        fe = _safe_array(_safe_getattr(model, "feature_effects"))
        if fe is not None and fe.ndim == 2:
            fnames = _feature_names(model, fe.shape[1])
            add_matrix("feature_effects", fe, topic_names, fnames)
            fse = _safe_array(_safe_getattr(model, "feature_effect_se"))
            if fse is not None:
                add_matrix("feature_effect_se", fse, topic_names, fnames)
        tp = _safe_array(_safe_getattr(model, "time_prevalence"))
        if tp is not None:
            labels = _safe_getattr(model, "time_labels")
            rows = [str(x) for x in labels] if labels is not None and len(labels) == tp.shape[0] else None
            add_matrix("time_prevalence", tp, rows, topic_names)
        tm = _safe_array(_safe_getattr(model, "transition_matrix"))
        if tm is not None:
            add_matrix("transition_matrix", tm, None, None)
    if name == "SAGE":
        ck = _safe_array(getattr(model, "content_kappa", None))
        if ck is not None:
            add_matrix("content_kappa", ck, topic_names, None)
    if name == "DTM":
        num_times = int(_safe_getattr(model, "num_times", 0) or 0)
        if num_times > 0:
            stack = np.stack(
                [np.asarray(model.topic_word(t), dtype=np.float64) for t in range(num_times)],
                axis=0,
            )
            add_matrix("topic_word_by_time", stack)
        try:
            drift_rows = []
            for t in range(len(topic_names)):
                drift = model.word_drift(t)
                for direction in ("rising", "falling"):
                    for term, delta in drift.get(direction, []):
                        drift_rows.append((
                            t, topic_names[t], direction, term, f"{float(delta):.12g}",
                        ))
            if drift_rows:
                path = os.path.join(out_dir, f"{prefix}word_drift.csv")
                _write_rows(
                    path, ["topic", "topic_name", "direction", "term", "delta"],
                    drift_rows,
                )
                files["word_drift"] = path
        except Exception:
            pass
    if name == "DETM":
        add_matrix("topic_word_over_time", getattr(model, "topic_word_over_time", None))
    if name == "TopicsOverTime":
        add_matrix("topic_time", getattr(model, "topic_time", None), topic_names, None)
        add_matrix("topic_time_peak", getattr(model, "topic_time_peak", None),
                   topic_names, None)
        add_matrix("topic_time_mean", getattr(model, "topic_time_mean", None),
                   topic_names, None)
    if name == "SupervisedLDA":
        add_matrix("coefficients", getattr(model, "coefficients", None), topic_names, None)
        add_matrix("coefficient_se", getattr(model, "coefficient_se", None),
                   topic_names, None)
        sigma2 = getattr(model, "sigma2", None)
        if isinstance(sigma2, (int, float, np.floating, np.integer)):
            path = os.path.join(out_dir, f"{prefix}model_constants.csv")
            _write_rows(path, ["name", "value"], [("sigma2", f"{float(sigma2):.12g}")])
            files["model_constants"] = path
    if name == "Scholar":
        add_matrix("covariate_effects", getattr(model, "covariate_effects", None),
                   topic_names, getattr(model, "covariate_names", None))
        add_matrix("content_effects", getattr(model, "content_effects", None),
                   topic_names, getattr(model, "content_names", None))


def export_model(model, out_dir, *, prefix="", topn=20, long=True,
                 include_draws=False, doc_meta=None):
    """Export every common result and available model-specific table to a folder.

    Returns a dictionary with the manifest path and every written artifact path.
    """
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    files["topic_word"] = export_topic_word(
        model, os.path.join(out_dir, f"{prefix}topic_word.csv"), long=long
    )
    files["doc_topic"] = export_doc_topic(
        model, os.path.join(out_dir, f"{prefix}doc_topic.csv"), doc_meta=doc_meta
    )
    files["top_words"] = export_top_words(
        model, os.path.join(out_dir, f"{prefix}top_words.csv"), n=topn
    )
    files["topic_summary"] = export_topic_summary(
        model, os.path.join(out_dir, f"{prefix}topic_summary.csv"), topn=min(8, topn)
    )
    _export_model_specific(model, out_dir, prefix, files)

    theta = np.asarray(model.doc_topic, dtype=np.float64)
    phi = _topic_word_matrix(model)
    arrays_path = os.path.join(out_dir, f"{prefix}arrays.npz")
    bundle = {"topic_word": phi, "doc_topic": theta}
    if include_draws:
        for attr in ("theta_draws", "posterior_doc_topic"):
            draws = _safe_array(getattr(model, attr, None))
            if draws is not None:
                bundle[f"draws_{attr}"] = draws
    np.savez_compressed(arrays_path, **bundle)
    files["arrays"] = arrays_path

    manifest = {
        "model": type(model).__name__,
        "num_topics": int(phi.shape[0]),
        "num_documents": int(theta.shape[0]),
        "vocabulary_size": int(phi.shape[1]),
        "topic_names": _topic_names(model),
        "exports": {key: os.path.basename(path) for key, path in files.items()},
        "includes_draws": bool(include_draws),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest_path = os.path.join(out_dir, f"{prefix}manifest.json")
    _ensure_parent(manifest_path)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    files["manifest"] = manifest_path
    return files


def export_panel(panel, path, *, fmt=None):
    """Write a visualization panel's ``to_frame`` table to CSV or JSON."""
    frame = panel.to_frame() if hasattr(panel, "to_frame") else panel
    if isinstance(frame, (list, tuple)) and frame and isinstance(frame[0], dict):
        frame = list(frame)
    elif isinstance(frame, (list, tuple)) and frame and not isinstance(frame[0], dict):
        frame = [dict(row) for row in frame]
    suffix = (fmt or os.path.splitext(path)[1].lstrip(".") or "csv").lower()
    _ensure_parent(path)
    if suffix == "json":
        if hasattr(frame, "to_dict"):
            payload = frame.to_dict(orient="records")
        else:
            payload = list(frame)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        return path
    if hasattr(frame, "to_csv"):
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path
    payload = list(frame)
    if payload and isinstance(payload[0], dict):
        header = list(payload[0].keys())
        rows = [[row.get(key, "") for key in header] for row in payload]
        return _write_rows(path, header, rows)
    return _write_rows(path, ["value"], [[row] for row in payload])


__all__ = [
    "export_topic_word", "export_doc_topic", "export_top_words",
    "export_topic_summary", "export_model", "export_panel",
]