from pathlib import Path

p = Path(r"F:\pytbci\tests\test_topics_over_time.py")
s = p.read_text(encoding="utf-8")
s += '''

import run_all


def test_tot_gold_present():
    npz, js = run_all.gold_paths("tot")
    assert npz.exists(), (
        f"missing {npz}; regenerate with python parity/tot_gold.py --regenerate"
    )
    assert js.exists(), f"missing provenance log {js}"


def test_tot_matches_committed_gold():
    r = run_all.run_case("tot")
    assert r["passes"], (
        f"TopicsOverTime gold mismatch: cosine {r['cosine']:.4f}, "
        f"center corr {r['center_corr']:.4f}, order_ok {r['order_ok']}, "
        f"mom_ok {r['mom_ok']}, beta_ok {r['beta_ok']}; details: {r}"
    )
'''
p.write_text(s, encoding="utf-8")
print("ok")