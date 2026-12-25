from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

import tbci


def main():
    assert "tbci.viz" not in sys.modules, "tbci.viz must stay lazy"
    tracked = ("pandas", "formulaic", "matplotlib", "plotly", "scipy", "pyLDAvis", "tbci.viz")
    loaded = sorted(m for m in tracked if m in sys.modules)
    assert not loaded, "unexpected modules loaded on import: %s" % loaded

    docs = [
        ["cat", "dog", "pet"],
        ["cat", "kitten", "vet"],
        ["dog", "puppy", "pet"],
        ["star", "moon", "sky"],
        ["planet", "star", "orbit"],
        ["moon", "sun", "sky"],
        ["cat", "pet", "puppy"],
        ["planet", "orbit", "star"],
        ["dog", "cat", "pet"],
        ["moon", "star", "sky"],
        ["cat", "dog", "kitten"],
        ["sun", "planet", "orbit"],
    ]
    X = np.column_stack([
        np.ones(len(docs)),
        np.array([0.0 if i < 6 else 1.0 for i in range(len(docs))]),
    ])

    lda = tbci.LDA(num_topics=3, seed=13).fit(docs, iters=20)
    print("LDA fit ok:", lda.topic_word.shape)
    stm = tbci.STM(num_topics=3, seed=13)
    stm.fit(docs, prevalence=X, iters=20)
    print("STM fit ok:", stm.topic_word.shape)

    with tempfile.TemporaryDirectory() as tmp:
        lda_path = os.path.join(tmp, "lda.bin")
        lda.save(lda_path)
        lda_loaded = tbci.LDA.load(lda_path)
        np.testing.assert_allclose(lda.topic_word, lda_loaded.topic_word)

        stm_path = os.path.join(tmp, "stm.bin")
        stm.save(stm_path)
        stm_loaded = tbci.STM.load(stm_path)
        np.testing.assert_allclose(stm.topic_word, stm_loaded.topic_word)
    print("save/load ok")

    present = sorted(m for m in tracked if m in sys.modules)
    print("tbci version:", tbci.__version__)
    print("python:", sys.version.split()[0])
    print("optional modules loaded after smoke:", present)


if __name__ == "__main__":
    main()