"""tools/make_subsets.py, the CPU half of tools/build_reference_cache.py, and src/reference_cache.py."""
import json

import numpy as np
import pytest
import torch

import build_reference_cache as brc
import make_subsets
from eval_files import TEACHER_FILE
from reference_cache import ReferenceEmbeddingCache


def _traj(i, correct=True, text=True, n_sub=2):
    chunks = [[{"chunk_id": str(10 * i + k), **({"text": f"p{10 * i + k}"} if text else {})} for k in range(3)]
              for _ in range(n_sub)]
    return {"query_id": f"q{i}", "query": f"question {i}", "thoughts": ["t"] * (n_sub + 1),
            "subqueries": [f" sub {i} {j} " for j in range(n_sub)] + [None], "answer": "a",
            "chunk_items": chunks, "hard_neg_chunk_items": [[{"chunk_id": "1", "text": "p1"}]] * n_sub,
            "em_score": 1.0 if correct else 0.0, "force_answer": False}


def _write_tree(root, n=40):
    for ds in ("nq", "hotpotqa"):
        d = root / ds / "train"
        d.mkdir(parents=True)
        items = [_traj(i, correct=i % 4 != 0, text=i % 5 != 0) for i in range(n)]
        items.append({**_traj(59), "thoughts": ["only one"]})           # malformed: dropped
        (d / TEACHER_FILE).write_text(json.dumps({"results": items}))
        (d / "AutoRefine_Qwen2.5-7B_other.json").write_text(json.dumps({"results": items}))   # not ours
    corpus = root / "wiki.jsonl"
    corpus.write_text("\n".join(json.dumps({"id": str(k), "contents": f"p{k}"}) for k in range(10 * n + 10)))
    return corpus


def test_make_subsets(tmp_path):
    src = tmp_path / "reasoning_steps"
    corpus = _write_tree(src)
    make_subsets.main(["--src", str(src) + "/", "--per-file", "20", "--corpus", str(corpus), "--no-full",
                       "--name", TEACHER_FILE])
    out = tmp_path / "reasoning_steps_subset20k"          # trailing slash doesn't put it inside src
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.json"))
    assert files == [f"hotpotqa/train/{TEACHER_FILE}", f"nq/train/{TEACHER_FILE}"]   # --name: AutoRefine skipped
    items = json.loads((out / "nq/train" / TEACHER_FILE).read_text())["results"]
    assert len(items) == 20 and all(x["em_score"] == 1.0 for x in items)
    assert all(c["text"] == f"p{c['chunk_id']}" for x in items for g in x["chunk_items"] for c in g)
    first = (out / "nq/train" / TEACHER_FILE).read_bytes()
    make_subsets.main(["--src", str(src), "--per-file", "20", "--corpus", str(corpus), "--no-full"])
    assert (out / "nq/train" / TEACHER_FILE).read_bytes() == first          # same subset, by default too
    assert len(list(out.rglob("*.json"))) == 4                             # default: every file, as we ran it


def test_make_subsets_reports_passages_missing_from_corpus(tmp_path):
    src = tmp_path / "rs"
    _write_tree(src)
    short = tmp_path / "short.jsonl"
    short.write_text(json.dumps({"id": "0", "contents": "x"}))
    with pytest.raises(SystemExit, match="not in"):
        make_subsets.main(["--src", str(src), "--corpus", str(short), "--no-full"])


@pytest.fixture
def cache_dir(tmp_path, corpus_and_shards):
    src = tmp_path / "subset"
    _write_tree(src)
    files, subqueries, ids, pool = brc.collect(str(src))
    assert "sub 3 1" in subqueries and None not in subqueries        # stripped, None dropped as dataset.py does
    out = tmp_path / "cache"
    emb, dim = brc.copy_passages(ids, str(corpus_and_shards["shards"]), str(out))
    assert np.array_equal(np.load(out / "passage_ids.npy"), ids)
    sub = np.random.default_rng(0).normal(size=(len(subqueries), dim)).astype(np.float32)
    np.save(out / "subquery_emb.npy", sub)
    (out / "subqueries.json").write_text(json.dumps(subqueries))
    torch.save({"dummy_pos_chunk_id_0": torch.ones(dim)}, out / "extra_passages.pt")
    (out / "meta.json").write_text(json.dumps({"check": {"cosine_mean": 0.9999}}))
    return out, ids, subqueries, sub


def test_reference_cache_rows_are_the_shard_rows(cache_dir, corpus_and_shards):
    out, ids, subqueries, sub = cache_dir
    cache = ReferenceEmbeddingCache(str(out))
    shards = np.concatenate([np.load(corpus_and_shards["shards"] / f"shard_index_{i:04d}.npy") for i in range(3)])
    ask = [int(ids[5]), str(ids[0]), "dummy_pos_chunk_id_0", str(ids[-1]), int(ids[5])]   # int, str, dummy, dupes
    got = cache.passages(ask, device="cpu")
    assert torch.equal(got[0], torch.from_numpy(shards[ids[5]].astype(np.float32)))
    assert torch.equal(got[1], torch.from_numpy(shards[ids[0]].astype(np.float32)))
    assert torch.equal(got[2], torch.ones(sub.shape[1]))
    assert torch.equal(got[0], got[4])
    assert torch.equal(cache.subqueries(["sub 3 1"], "cpu")[0], torch.from_numpy(sub[subqueries.index("sub 3 1")]))
    with pytest.raises(KeyError, match="not in the reference cache"):
        cache.passages([int(ids[-1]) + 1], "cpu")
    with pytest.raises(KeyError, match="not in the reference cache"):
        cache.subqueries(["never seen"], "cpu")


def test_reference_cache_refuses_a_failed_build(cache_dir):
    out = cache_dir[0]
    (out / "meta.json").write_text(json.dumps({"check": {"cosine_mean": 0.9}}))
    with pytest.raises(ValueError, match="failed its build check"):
        ReferenceEmbeddingCache(str(out))
    (out / "meta.json").write_text(json.dumps({"check": {"cosine_mean": 0.9}, "forced": True}))
    ReferenceEmbeddingCache(str(out))


def test_cache_check_numbers():
    fresh = torch.nn.functional.normalize(torch.randn(36, 8), dim=-1)
    same = brc.compare(fresh, fresh.clone(), torch.randn(5, 8), temperature=0.03)
    assert same["cosine_mean"] == pytest.approx(1.0) and same["teacher_kl_mean"] == pytest.approx(0, abs=1e-6)
    assert same["teacher_top1_agree"] == 1.0
    other = brc.compare(fresh, torch.randn(36, 8), torch.randn(5, 8), temperature=0.03)
    assert other["cosine_mean"] < 0.99
