"""合并 NLTK、jieba 与项目内置停用词库，生成包内去重停用词资源。

运行方式::

    python scripts/update_stopwords.py

输入来源:
- python/tbci/shared/_data/stopwords_iso.json
- stopwords-master 目录下的全部文本词表
- 已安装 NLTK 且可读取的 stopwords 语料
- 已安装 jieba 时其分析器已配置的停用词，以及项目根目录可选的 jieba_stopwords.txt

输出:
- python/tbci/shared/_data/stopwords_merged.json
- python/tbci/shared/_data/stopwords_merged_manifest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "python" / "tbci" / "shared" / "_data"
ISO_PATH = DATA / "stopwords_iso.json"
MERGED_PATH = DATA / "stopwords_merged.json"
MANIFEST_PATH = DATA / "stopwords_merged_manifest.json"
LOCAL_DIR = ROOT / "stopwords-master"

NLTK_NAME_TO_CODE = {
    "albanian": "sq",
    "arabic": "ar",
    "azerbaijani": "az",
    "basque": "eu",
    "belarusian": "be",
    "bengali": "bn",
    "catalan": "ca",
    "chinese": "zh",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hebrew": "he",
    "hinglish": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "kazakh": "kk",
    "nepali": "ne",
    "norwegian": "no",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "slovene": "sl",
    "spanish": "es",
    "swedish": "sv",
    "tajik": "tg",
    "tamil": "ta",
    "turkish": "tr",
    "uzbek": "uz",
}


def _read_lines(path: Path) -> list:
    words = []
    with open(path, encoding="utf-8-sig", errors="ignore") as fh:
        for line in fh:
            word = line.strip()
            if word and not word.startswith("#"):
                words.append(word)
    return words


def _load_iso() -> dict:
    if not ISO_PATH.exists():
        raise FileNotFoundError(f"缺少基础词表文件: {ISO_PATH}")
    with open(ISO_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _load_local() -> dict:
    files = {}
    if not LOCAL_DIR.exists():
        return files
    for path in sorted(LOCAL_DIR.glob("*.txt")):
        files[path.name] = _read_lines(path)
    return files


def _load_nltk() -> dict:
    result = {}
    try:
        from nltk.corpus import stopwords as nltk_stopwords
        fileids = nltk_stopwords.fileids()
    except Exception:
        return result
    for fileid in fileids:
        code = NLTK_NAME_TO_CODE.get(fileid.strip().lower())
        if not code:
            continue
        try:
            result[fileid] = list(nltk_stopwords.words(fileid))
        except Exception:
            continue
    return result


def _load_jieba() -> list:
    words = []
    try:
        from jieba import analyse
        for attr in ("stop_words",):
            collector = getattr(analyse, attr, None)
            if isinstance(collector, (set, list, tuple)):
                words.extend(str(w) for w in collector)
        default = getattr(analyse, "default_tfidf", None)
        collector = getattr(default, "stop_words", None)
        if isinstance(collector, (set, list, tuple)):
            words.extend(str(w) for w in collector)
    except Exception:
        pass
    extra = ROOT / "jieba_stopwords.txt"
    if extra.exists():
        words.extend(_read_lines(extra))
    return words


def build() -> dict:
    iso = _load_iso()
    merged = {}
    sources = {}

    def add(code: str, words, source: str) -> int:
        bucket = merged.setdefault(code, set())
        before = len(bucket)
        bucket.update(str(w).lower() for w in words if str(w).strip())
        added = len(bucket) - before
        sources.setdefault(code, {})[source] = {"read": len(list(words)), "added": added}
        return added

    for code, words in iso.items():
        add(code, words, "stopwords_iso")

    local_files = _load_local()
    local_zh = []
    for words in local_files.values():
        local_zh.extend(words)
    if local_zh:
        add("zh", local_zh, "local_stopwords_master")

    nltk_sets = _load_nltk()
    for fileid, words in nltk_sets.items():
        code = NLTK_NAME_TO_CODE[fileid.strip().lower()]
        add(code, words, f"nltk_{fileid}")

    jieba_words = _load_jieba()
    if jieba_words:
        add("zh", jieba_words, "jieba")

    ordered = {code: sorted(merged[code]) for code in sorted(merged)}
    with open(MERGED_PATH, "w", encoding="utf-8") as fh:
        json.dump(ordered, fh, ensure_ascii=False, indent=0, sort_keys=True)
        fh.write("\n")

    manifest = {
        "languages": len(ordered),
        "total_entries": sum(len(v) for v in ordered.values()),
        "local_files": {name: len(words) for name, words in local_files.items()},
        "nltk_fileids": sorted(nltk_sets),
        "jieba_extra": len(jieba_words),
        "sources": sources,
    }
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")
    return manifest


if __name__ == "__main__":
    info = build()
    print("merged languages:", info["languages"])
    print("merged entries:", info["total_entries"])
    print("local files:", ", ".join(f"{k}={v}" for k, v in sorted(info["local_files"].items())))
    print("nltk fileids:", ", ".join(info["nltk_fileids"]))
    print("jieba extra words:", info["jieba_extra"])
    print("zh entries:", info["sources"].get("zh", {}))
    sys.exit(0)