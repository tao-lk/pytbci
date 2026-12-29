"""Benchmark causal discovery entry points and verify progress hook coverage."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _data(n, p, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    for j in range(1, p):
        x[:, j] += 0.7 * x[:, j - 1]
    return x


def _timed(fn):
    calls = []

    def cb(done, total, info=None):
        calls.append((int(done), int(total)))

    start = time.perf_counter()
    result = fn(cb)
    elapsed = time.perf_counter() - start
    return {
        "seconds": round(elapsed, 4),
        "ticks": len(calls),
        "last_tick": calls[-1] if calls else None,
        "result": result,
    }


def main():
    from tbci.causallearn.search.ConstraintBased.FCI import fci
    from tbci.causallearn.search.ConstraintBased.PC import pc
    from tbci.causallearn.search.FCMBased.lingam import DirectLiNGAM, ICALiNGAM
    from tbci.causallearn.search.PermutationBased.BOSS import boss
    from tbci.causallearn.search.PermutationBased.GRaSP import grasp
    from tbci.causallearn.search.ScoreBased.ExactSearch import bic_exact_search
    from tbci.causallearn.search.ScoreBased.GES import ges

    x = _data(1000, 10, 0)
    rows = []

    def add(name, fn):
        entry = _timed(fn)
        result = entry.pop("result")
        if name == "ges":
            entry["score"] = float(result["score"])
            entry["edges"] = int(np.count_nonzero(result["G"].graph))
        if name in ("boss", "grasp"):
            entry["edges"] = int(np.count_nonzero(result.graph))
        if name in ("pc", "fci"):
            graph = result[0] if isinstance(result, tuple) else result
            graph = getattr(graph, "G", graph)
            entry["edges"] = int(np.count_nonzero(graph.graph))
        rows.append({"method": name, **entry})

    add("pc", lambda cb: pc(x, show_progress=False, progress=cb))
    add("fci", lambda cb: fci(x, show_progress=False, progress=cb))
    add("ges", lambda cb: ges(x, score_func="local_score_BIC_from_cov", progress=cb))
    add("boss", lambda cb: boss(x, verbose=False, progress=cb))
    add("grasp", lambda cb: grasp(x, verbose=False, progress=cb))
    add("exact_astar", lambda cb: bic_exact_search(x, search_method="astar", progress=cb))
    add("exact_dp", lambda cb: bic_exact_search(x, search_method="dp", progress=cb))
    add("direct_lingam", lambda cb: DirectLiNGAM(random_state=0).fit(x, progress=cb))
    add("ica_lingam", lambda cb: ICALiNGAM(random_state=0, max_iter=200).fit(x, progress=cb))

    dense = _data(200, 16, 7)
    add("ges_dense16", lambda cb: ges(dense, score_func="local_score_BIC_from_cov", progress=cb))

    out = Path(__file__).resolve().parent / "causallearn_results.json"
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()