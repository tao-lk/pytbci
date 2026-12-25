"""Build the Chinese and English template datasets used by the examples.

The text column is real prose: Chinese paragraphs come from a directory of
policy documents supplied with --zh-source, and English posts come from
examples/poliblog.csv. The panel ids, treatment design, instruments, running
variable and regression outcomes are generated around the real text so every
topic model and causal estimator in tbci has valid fields to debug against.

Usage:
    python examples/build_template_datasets.py --zh-source path/to/zh_txt
    python examples/build_template_datasets.py --zh-source path/to/zh_txt \
        --out-dir examples/data
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from tbci.shared.stopwords import resolve_stopwords
from tbci.shared.tokenization import Tokenizer

ZH_DOMAIN = [
    "人工智能", "教育强国", "数字教育", "智慧教育", "人才培养", "产教融合",
    "教育数字化", "高等教育", "基础教育", "职业教育", "课程体系", "教师队伍",
]
ZH_KEYWORDS = ZH_DOMAIN + ["数据", "创新", "安全", "治理", "平台", "资源"]
EN_KEYWORDS = [
    "polit", "govern", "polic", "econom", "educ", "health", "secur",
    "technolog", "war", "tax", "budget", "school",
]
PROVINCES = [
    "北京", "天津", "河北", "山西", "内蒙古", "辽宁", "吉林", "黑龙江",
    "上海", "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南",
    "湖北", "湖南", "广东", "广西", "海南", "重庆", "四川", "贵州",
    "云南", "西藏", "陕西", "甘肃", "青海", "宁夏", "新疆",
]

SCHEMA = [
    "doc_id", "lang", "text", "tokens", "source_corpus", "source_doc",
    "source_group", "source_time",
    "unit_id", "time", "cluster", "stratum", "group",
    "first_treat", "did_treat", "event_time",
    "x1", "x2", "x3", "text_score",
    "treatment", "instrument", "weight",
    "running", "rd_treat", "y_continuous", "y_binary", "y_rd", "y_panel",
    "y_scm", "scm_treated_unit", "sentiment_seed",
]


def _standardize(values):
    arr = np.asarray(values, dtype=np.float64)
    std = float(arr.std())
    if std <= 0.0:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def _sigmoid(values):
    arr = np.clip(np.asarray(values, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-arr))


def _read_chinese_paragraphs(source_dir):
    files = sorted(Path(source_dir).glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            "no .txt policy documents found under --zh-source: %s" % source_dir
        )
    rows = []
    for path in files:
        region = "中央" if "中共中央" in path.name or "国务院" in path.name else "其他"
        for province in PROVINCES:
            if province in path.name:
                region = province
                break
        year_match = re.search(r"(20\d{2})", path.name)
        year = int(year_match.group(1)) if year_match else 2025
        text = path.read_text(encoding="utf-8", errors="ignore")
        for index, line in enumerate(text.splitlines(), start=1):
            line = " ".join(line.split())
            if len(line) < 25:
                continue
            rows.append({
                "source_doc": path.name,
                "source_group": region,
                "source_time": year,
                "paragraph": index,
                "text": line,
            })
    if not rows:
        raise ValueError("no paragraph with at least 25 characters was found")
    return rows


def _read_english_posts(path, limit=None):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for index, row in enumerate(reader):
            text = " ".join((row.get("text") or "").split())
            if len(text) < 40:
                continue
            rows.append({
                "source_doc": "poliblog:%d" % index,
                "source_group": row.get("rating", ""),
                "source_time": int(float(row.get("day", 0) or 0)),
                "source_blog": row.get("blog", ""),
                "text": text,
            })
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError("no usable English posts found in %s" % path)
    return rows


def _tokenize_zh(texts):
    tokenizer = Tokenizer(
        backend="jieba",
        language="zh",
        stopwords="zh",
        domain_dict=ZH_DOMAIN,
    )
    return [tokenizer(text) for text in texts]


def _tokenize_en(texts):
    try:
        from nltk.tokenize import word_tokenize
    except ImportError as exc:
        raise ImportError("English template generation requires nltk") from exc
    stop = resolve_stopwords("en")
    tokenized = []
    for text in texts:
        raw = word_tokenize(text)
        tokens = [
            token.lower()
            for token in raw
            if token.isalpha() and len(token) >= 3 and token.lower() not in stop
        ]
        tokenized.append(tokens)
    return tokenized


def _score_tokens(token_lists, language):
    keywords = ZH_KEYWORDS if language == "zh" else EN_KEYWORDS
    values = []
    for tokens in token_lists:
        if language == "zh":
            hits = sum(1 for token in tokens if token in keywords)
        else:
            hits = sum(
                1 for token in tokens
                if any(token.startswith(keyword) for keyword in keywords)
            )
        values.append(hits / math.sqrt(max(len(tokens), 1)))
    return _standardize(values)


def _build_dataset(records, token_lists, language, seed):
    rng = np.random.default_rng(seed)
    n = len(records)
    if n < 300:
        raise ValueError("at least 300 usable real documents are required; got %d" % n)
    n_periods = 6
    rows_needed = n
    if n % n_periods != 0:
        raise ValueError("the template row count must be a multiple of 6")
    n_units = n // n_periods
    # Shuffle once so each unit-period receives a different real document.
    order = rng.permutation(n)[:rows_needed]
    text_score = _score_tokens(token_lists, language)

    cohorts = np.zeros(n_units, dtype=int)
    for unit in range(n_units):
        if unit >= 16:
            cohorts[unit] = ((unit - 16) // 16) % 4 + 1
    unit_alpha = rng.normal(scale=0.5, size=n_units)
    unit_x3 = rng.normal(size=n_units)
    time_fe = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    records_out = []
    for slot, doc_index in enumerate(order):
        unit = slot // n_periods
        period = slot % n_periods
        record = records[int(doc_index)]
        tokens = token_lists[int(doc_index)]
        first_treat = int(cohorts[unit])
        did_treat = int(first_treat > 0 and period >= first_treat)
        # event_time follows event_study(): first treated period, blank if never treated.
        event_time = "" if first_treat == 0 else first_treat

        x1 = float(rng.normal())
        x2 = float(unit_x3[unit] + 0.3 * rng.normal())
        x3 = float(rng.normal())
        score = float(text_score[int(doc_index)])

        instrument = int(rng.random() < 0.5)
        p0 = _sigmoid(-0.35 + 0.45 * x1 - 0.35 * x2)
        p1 = _sigmoid(0.55 + 0.55 * x1 - 0.25 * x2)
        d0 = int(rng.random() < p0)
        d1 = int(rng.random() < p1)
        if d1 < d0:
            d1 = d0
        treatment = int(d1 if instrument else d0)

        noise_cs = float(rng.normal(scale=0.35))
        y_continuous = (
            0.6 + 0.7 * x1 - 0.4 * x2 + 0.35 * x3 + 0.5 * score
            + 1.6 * treatment + noise_cs
        )
        y_binary = int(
            rng.random() < _sigmoid(y_continuous - 0.8)
        )

        running = float(rng.uniform(-1.0, 1.0))
        rd_treat = int(running >= 0.0)
        y_rd = (
            0.8 + 0.7 * running + 0.35 * running * running
            + 1.25 * rd_treat + 0.25 * x1 + float(rng.normal(scale=0.12))
        )

        dynamic_effect = 0.0
        if first_treat > 0 and period >= first_treat:
            horizon = period - first_treat + 1
            dynamic_effect = 0.7 + 0.25 * horizon + 0.15 * first_treat
        y_panel = (
            unit_alpha[unit] + time_fe[period] + 0.45 * x1 - 0.3 * x2
            + 0.35 * score + dynamic_effect + 0.3 * treatment
            + float(rng.normal(scale=0.2))
        )
        y_scm = (
            0.4 * unit_alpha[unit] + 0.35 * period + 0.25 * x1
            + 0.3 * score + float(rng.normal(scale=0.15))
            + (2.1 if unit == 0 and period >= 3 else 0.0)
        )

        out = {
            "doc_id": "%s_%04d" % (language, slot),
            "lang": language,
            "text": record["text"],
            "tokens": " ".join(tokens),
            "source_corpus": "zh_policy" if language == "zh" else "poliblog",
            "source_doc": record["source_doc"],
            "source_group": record["source_group"],
            "source_time": record["source_time"],
            "unit_id": unit,
            "time": period,
            "cluster": unit % 20,
            "stratum": record["source_group"],
            "group": "group_%d" % (unit % 3),
            "first_treat": first_treat,
            "did_treat": did_treat,
            "event_time": event_time,
            "x1": round(x1, 6),
            "x2": round(x2, 6),
            "x3": round(x3, 6),
            "text_score": round(score, 6),
            "treatment": treatment,
            "instrument": instrument,
            "weight": round(float(np.exp(0.1 * x1)), 6),
            "running": round(running, 6),
            "rd_treat": rd_treat,
            "y_continuous": round(float(y_continuous), 6),
            "y_binary": y_binary,
            "y_rd": round(float(y_rd), 6),
            "y_panel": round(float(y_panel), 6),
            "y_scm": round(float(y_scm), 6),
            "scm_treated_unit": int(unit == 0),
            "sentiment_seed": round(float(_sigmoid(0.7 * x1 - 0.4 * x2 + 0.3 * score)), 6),
        }
        if language == "en":
            out["source_blog"] = record.get("source_blog", "")
        records_out.append(out)
    return records_out


def _write_csv(rows, path, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zh-source", default=None,
                        help="directory of real Chinese .txt policy documents")
    parser.add_argument("--en-source", default=str(ROOT / "examples" / "poliblog.csv"),
                        help="CSV with columns rating,day,blog,text")
    parser.add_argument("--out-dir", default=str(ROOT / "examples" / "data"))
    parser.add_argument("--rows", type=int, default=480,
                        help="balanced panel rows; must be a multiple of 80")
    args = parser.parse_args(argv)

    if args.rows % 80 != 0:
        parser.error("--rows must be a multiple of 80")
    n_units = args.rows // 6
    if n_units < 80:
        parser.error("--rows must be at least 480")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.zh_source:
        parser.error("--zh-source is required to regenerate the Chinese template")
    zh_records = _read_chinese_paragraphs(args.zh_source)
    en_records = _read_english_posts(args.en_source)
    ds_rng = np.random.default_rng(20261225)
    zh_idx = ds_rng.permutation(len(zh_records))[:args.rows]
    en_idx = ds_rng.permutation(len(en_records))[:args.rows]
    zh_records = [zh_records[i] for i in zh_idx]
    en_records = [en_records[i] for i in en_idx]
    zh_tokens = _tokenize_zh([row["text"] for row in zh_records])
    en_tokens = _tokenize_en([row["text"] for row in en_records])

    zh_rows = _build_dataset(zh_records, zh_tokens, "zh", seed=20261225)
    en_rows = _build_dataset(en_records, en_tokens, "en", seed=20261226)
    zh_fields = SCHEMA
    en_fields = SCHEMA[:SCHEMA.index("source_time") + 1] + ["source_blog"] + SCHEMA[SCHEMA.index("source_time") + 1:]
    _write_csv(zh_rows, out_dir / "zh_template.csv", zh_fields)
    _write_csv(en_rows, out_dir / "en_template.csv", en_fields)
    print("wrote %d rows to %s" % (len(zh_rows), out_dir / "zh_template.csv"))
    print("wrote %d rows to %s" % (len(en_rows), out_dir / "en_template.csv"))


if __name__ == "__main__":
    main()