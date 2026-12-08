"""Shared fixtures. Every test runs on CPU with synthetic data: no GPU, no downloads."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(REPO, "src"), os.path.join(REPO, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("USE_WANDB", "false")


@pytest.fixture(scope="session")
def corpus_and_shards(tmp_path_factory):
    """A small fake wiki corpus and fp16 embedding shards laid out like the released ones:
    row i of the concatenated shards is line i of the jsonl. Vectors have norm ~100 like the
    real shards, so anything that forgets to normalize gets caught. Shared by all tests: don't modify."""
    rng = np.random.default_rng(0)
    n, dim, sizes = 600, 32, [250, 250, 100]
    centers = rng.normal(size=(12, dim))
    x = centers[rng.integers(0, 12, n)] + 0.35 * rng.normal(size=(n, dim))
    x = x / np.linalg.norm(x, axis=1, keepdims=True) * rng.uniform(90, 120, size=(n, 1))
    corpus_dir = tmp_path_factory.mktemp("data") / "corpus"
    shard_dir = corpus_dir / "shards"
    shard_dir.mkdir(parents=True)
    start = 0
    for i, s in enumerate(sizes):
        np.save(shard_dir / f"shard_index_{i:04d}.npy", x[start:start + s].astype(np.float16))
        start += s
    lines = [json.dumps({"id": str(i), "contents": f"\"Title {i}\"\npassage number {i} é"}) for i in range(n)]
    (corpus_dir / "wiki.jsonl").write_text("\n".join(lines))   # no trailing newline, on purpose
    unit = x.astype(np.float16).astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    return {"dir": corpus_dir, "shards": shard_dir, "corpus": corpus_dir / "wiki.jsonl", "unit": unit,
            "n": n, "dim": dim}
