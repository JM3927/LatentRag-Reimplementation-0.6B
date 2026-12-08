"""The CPU retrieval stack: shard listing, the IVF-PQ index builder, the retriever and its REST server."""
import os
import shutil

import numpy as np
import pytest
from omegaconf import OmegaConf

faiss = pytest.importorskip("faiss")

import build_ivfpq  # noqa: E402
from retriever.ivfpq_retriever import IVFPQRetriever  # noqa: E402
from retriever.shards import list_shard_files  # noqa: E402

NLIST, M = 16, 8


def _build(cs, out, **kw):
    args = ["--shards", str(cs["shards"]), "--out", str(out), "--nlist", str(kw.get("nlist", NLIST)),
            "--m", str(kw.get("m", M)), "--train-size", "600", "--threads", "1",
            "--save-every", str(kw.get("save_every", 20))]
    build_ivfpq.main(args)
    return os.path.join(out, f"wiki18_ivf{kw.get('nlist', NLIST)}_pq{kw.get('m', M)}.index")


@pytest.fixture(scope="module")
def built(corpus_and_shards, tmp_path_factory):
    index_path = _build(corpus_and_shards, tmp_path_factory.mktemp("index") / "ivfpq")
    return corpus_and_shards, index_path


def _retriever(cs, index_path, tmp_path, **ivf):
    cfg = OmegaConf.create({
        "retriever": {"retriever_tag": "qwen3-embedding-0.6b", "top_k": 3, "retrieval_batch_size": 7,
                      "corpus_path": str(cs["dir"]), "corpus_index_folder": "shards", "corpus_file": "wiki.jsonl"},
        "ivfpq": {"index_path": index_path, "offsets_path": str(tmp_path / "wiki.offsets.npy"),
                  "nprobe": ivf.get("nprobe", NLIST), "rerank_candidates": ivf.get("rerank_candidates", cs["n"]),
                  "omp_threads": 1},
    })
    return IVFPQRetriever(cfg)


# ------------------------------------------------------------------------- shard listing
def test_shard_listing_ignores_strays_and_refuses_gaps(tmp_path):
    for name in ["shard_index_0000.npy", "shard_index_0001.npy", "shard_index_0002.npy",
                 "shard_index_0001_old.npy", "shard_index_10.npy"]:
        np.save(tmp_path / name, np.zeros((2, 4), np.float16))
    assert [os.path.basename(p) for p in list_shard_files(tmp_path)] == \
        ["shard_index_0000.npy", "shard_index_0001.npy", "shard_index_0002.npy"]
    os.remove(tmp_path / "shard_index_0001.npy")
    with pytest.raises(FileNotFoundError, match="shard_index_0001.npy"):
        list_shard_files(tmp_path)
    os.remove(tmp_path / "shard_index_0000.npy")                 # a missing first shard too
    np.save(tmp_path / "shard_index_0001.npy", np.zeros((2, 4), np.float16))
    with pytest.raises(FileNotFoundError, match="shard_index_0000.npy"):
        list_shard_files(tmp_path)
    with pytest.raises(FileNotFoundError):
        list_shard_files(tmp_path / "nothing")


# ------------------------------------------------------------------------- index builder
def test_build_refuses_saved_index_with_other_settings(built, tmp_path):
    cs, index_path = built
    out = tmp_path / "ivfpq"     # a folder holding a trained index, and a rerun with other settings
    shutil.copytree(os.path.dirname(index_path), out)
    os.remove(out / os.path.basename(index_path))
    with pytest.raises(SystemExit, match="built with nlist 16"):
        _build(cs, out, nlist=8)
    with pytest.raises(SystemExit, match="m 8, not nlist 16, m 4"):
        _build(cs, out, m=4)


def test_build_checks_a_partial_index_too(built, tmp_path):
    cs, index_path = built
    out = tmp_path / "ivfpq"
    shutil.copytree(os.path.dirname(index_path), out)
    partial = faiss.read_index(str(out / "trained.index"))
    partial.add(build_ivfpq.unit(np.load(cs["shards"] / "shard_index_0000.npy")))
    faiss.write_index(partial, str(out / "partial.index"))
    os.remove(out / "trained.index")
    os.remove(out / os.path.basename(index_path))
    # a trained index made with --m 4 next to a partial made with --m 8
    other = faiss.index_factory(cs["dim"], f"IVF{NLIST},PQ4", faiss.METRIC_INNER_PRODUCT)
    other.train(cs["unit"])
    faiss.write_index(other, str(out / "trained.index"))
    with pytest.raises(SystemExit, match="partial.index was built with"):
        _build(cs, out, m=4)


def test_build_resume_from_partial_equals_clean_build(built, tmp_path, capsys):
    cs, index_path = built
    clean = faiss.read_index(index_path)
    # as if the build stopped after the first shard: trained.index and a 1-shard partial.index
    out = tmp_path / "b"
    shutil.copytree(os.path.dirname(index_path), out)
    partial = faiss.read_index(str(out / "trained.index"))
    partial.add(build_ivfpq.unit(np.load(cs["shards"] / "shard_index_0000.npy")))
    faiss.write_index(partial, str(out / "partial.index"))
    os.remove(out / f"wiki18_ivf{NLIST}_pq{M}.index")
    capsys.readouterr()
    resumed = faiss.read_index(_build(cs, out, save_every=1))
    assert "resuming at shard 1" in capsys.readouterr().out          # shard 0 isn't added again
    q = cs["unit"][:20]
    for idx in (clean, resumed):
        faiss.extract_index_ivf(idx).nprobe = NLIST
    assert np.array_equal(clean.search(q, 5)[1], resumed.search(q, 5)[1])


# ------------------------------------------------------------------------- retriever
def test_exact_rerank_equals_brute_force(built, tmp_path):
    cs, index_path = built
    ret = _retriever(cs, index_path, tmp_path)
    q = cs["unit"][::17] + 0.01
    scores, ids = ret.search(ret._unit(q), 5)
    exact = ret._unit(q) @ cs["unit"].T
    assert np.array_equal(ids, np.argsort(-exact, axis=1, kind="stable")[:, :5])
    assert np.allclose(scores, np.take_along_axis(exact, ids, 1), atol=1e-5)


def test_embedding_mode_items_text_and_batches(built, tmp_path):
    cs, index_path = built
    ret = _retriever(cs, index_path, tmp_path)
    q = cs["unit"][[3, 250, 599]] * 50          # unnormalized input is fine
    out = ret.retrieve_with_embeddings(q, top_k=2)
    assert [len(r) for r in out.results] == [2, 2, 2]
    first = [r[0] for r in out.results]
    assert [c.chunk_id for c in first] == ["3", "250", "599"]          # chunk id = corpus line, as str
    assert first[1].text == "\"Title 250\"\npassage number 250 é"     # last line has no newline
    assert out.end_time >= out.start_time
    one = ret.retrieve_with_embeddings(cs["unit"][250], top_k=1)        # a single 1-D embedding
    assert one.results[0][0].chunk_id == "250"


def test_edge_cases(built, tmp_path):
    cs, index_path = built
    ret = _retriever(cs, index_path, tmp_path)
    assert ret.retrieve_with_embeddings(np.empty((0, cs["dim"]))).results == []
    assert ret.retrieve_with_embeddings(cs["unit"][:2], top_k=0).results == [[], []]
    big = ret.retrieve_with_embeddings(cs["unit"][:1], top_k=cs["n"] + 50)   # more than exists
    assert len(big.results[0]) == cs["n"]
    mixed = np.stack([np.zeros(cs["dim"]), cs["unit"][4], np.full(cs["dim"], np.nan)])
    out = ret.retrieve_with_embeddings(mixed, top_k=1)          # a broken query gets nothing, the rest work
    assert out.results[0] == [] and out.results[2] == [] and out.results[1][0].chunk_id == "4"
    with pytest.raises(ValueError, match="shape"):
        ret.retrieve_with_embeddings(np.ones((1, cs["dim"] + 1)))
    with pytest.raises(ValueError, match="No encoder"):
        ret.retrieve_with_text(["a question"])
    assert ret.retrieve_with_text([]).results == []                 # no encoder needed for nothing


class _StubEncoder:
    """Encodes 'row N' as passage N's vector, like a perfect query encoder."""
    def __init__(self, unit):
        self.unit = unit

    def eval(self):
        return self

    def single_batch_encode(self, texts, is_query=True):
        return np.stack([self.unit[int(t.split()[1])] for t in texts]).astype(np.float32)


def test_text_mode_with_encoder(built, tmp_path):
    cs, index_path = built
    ret = _retriever(cs, index_path, tmp_path)
    ret.set_encoder(_StubEncoder(cs["unit"]))
    out = ret.retrieve_with_text(["row 5", "row 400"], top_k=1)
    assert [r[0].chunk_id for r in out.results] == ["5", "400"]
    assert ret.retrieve_with_text("row 7", top_k=1).results[0][0].chunk_id == "7"


def test_index_size_must_match_corpus(built, tmp_path):
    cs, index_path = built
    copy = dict(cs, dir=tmp_path / "corpus")
    shutil.copytree(cs["dir"], copy["dir"])
    with open(copy["dir"] / "wiki.jsonl", "a") as f:
        f.write("\n" + '{"id": "600", "contents": "extra"}')
    with pytest.raises(ValueError, match="size mismatch"):
        _retriever(copy, index_path, tmp_path)


def test_rest_server_matches_the_original_api(built, tmp_path):
    from fastapi.testclient import TestClient
    import launch_retriever_server_ivfpq as server
    from retriever.rest_retriever import RESTRetriever  # noqa: F401  (the client the evals use)

    cs, index_path = built
    server.retriever = _retriever(cs, index_path, tmp_path)
    client = TestClient(server.app)
    assert client.get("/retriever_info").json() == {"retriever_tag": "qwen3-embedding-0.6b"}
    body = client.post("/retrieve", json={"queries": cs["unit"][[9]].tolist(), "topk": 2,
                                          "mode": "embedding"}).json()
    assert body["success"] and body["results"]["results"][0][0]["chunk_id"] == "9"
    assert set(body["results"]) >= {"results", "start_time", "end_time"}
    assert isinstance(body["results"]["results"][0][0]["score"], float)
    zero = client.post("/retrieve", json={"queries": [[0.0] * cs["dim"]], "mode": "embedding"})
    assert zero.status_code == 200 and zero.json()["results"]["results"] == [[]]   # no passages, no failure
    assert client.post("/retrieve", json={"queries": [[1.0] * (cs["dim"] + 1)], "mode": "embedding"}).status_code == 400
    assert client.post("/retrieve", json={"queries": ["q"], "mode": "text"}).status_code == 400   # no encoder
    assert client.post("/retrieve", json={"queries": ["q"], "mode": "other"}).json()["success"] is False


def test_recall_check_reads_the_embeddings_evaluate_saves(tmp_path):
    from check_retriever_recall import load_query_embeddings
    e = lambda v: np.full((1, 4), v, dtype=np.float32)   # noqa: E731  one round's (1, dim) vector
    for per_question in ([[e(1), e(2)], [e(3)]], [[e(1), e(2)], [e(3), e(4)]]):   # ragged and equal lengths
        path = tmp_path / "x_subquery_embeddings.npy"
        np.save(path, np.array(per_question, dtype=object), allow_pickle=True)   # as evaluate.py saves them
        got = load_query_embeddings(path)
        assert got.shape == (sum(len(q) for q in per_question), 4) and got[0, 0] == 1
    np.save(tmp_path / "plain.npy", np.ones((5, 4)))
    assert load_query_embeddings(tmp_path / "plain.npy").shape == (5, 4)



def test_requests_larger_than_one_batch(built, tmp_path):
    cs, index_path = built
    ret = _retriever(cs, index_path, tmp_path)           # retrieval_batch_size 7
    rows = list(range(0, 600, 30))                       # 20 queries: 3 batches
    q = cs["unit"][rows].copy()
    q[9] = 0                                             # a broken query in the second batch
    out = ret.retrieve_with_embeddings(q, top_k=1)
    assert [r[0].chunk_id if r else None for r in out.results] == \
        [str(r) if i != 9 else None for i, r in enumerate(rows)]
    ret.set_encoder(_StubEncoder(cs["unit"]))
    text = ret.retrieve_with_text([f"row {r}" for r in rows], top_k=1)
    assert [r[0].chunk_id for r in text.results] == [str(r) for r in rows]


def test_rest_client_against_the_server(built, tmp_path, monkeypatch):
    """RESTRetriever (what evaluate.py uses) talking to this server, through FastAPI's test client."""
    import threading
    import time

    import requests
    from fastapi.testclient import TestClient

    import launch_retriever_server_ivfpq as server
    from retriever.rest_retriever import RESTRetriever

    cs, index_path = built
    server.retriever = _retriever(cs, index_path, tmp_path)
    server.retriever.set_encoder(_StubEncoder(cs["unit"]))
    client = TestClient(server.app)
    monkeypatch.setattr(requests, "get", lambda url, **kw: client.get(url.replace("http://test", ""), **kw))
    monkeypatch.setattr(requests, "post", lambda url, **kw: client.post(url.replace("http://test", ""), **kw))
    rest = RESTRetriever(OmegaConf.create({"retriever": {"retriever_tag": "qwen3-embedding-0.6b",
                                                         "base_url": "http://test"}}))
    emb = rest.retrieve_with_embeddings(cs["unit"][[11, 400]].astype(np.float16), top_k=2)   # as LatentRAG sends
    assert [r[0].chunk_id for r in emb.results] == ["11", "400"]
    txt = rest.retrieve_with_text(["row 42"], top_k=1)
    assert txt.results[0][0].chunk_id == "42" and txt.results[0][0].text.endswith("passage number 42 é")
    for out in (emb, txt):   # what evaluate.py reports as retrieval time
        assert 0 <= out.end_time - out.start_time <= out.total_end_time - out.total_start_time

    # time spent waiting for another client's lock is not retrieval time
    held = threading.Event()

    def hold_lock():
        with server.retriever.lock:
            held.set()
            time.sleep(0.3)
    t = threading.Thread(target=hold_lock)
    t.start()
    held.wait()
    waited = rest.retrieve_with_embeddings(cs["unit"][[5]], top_k=1)
    t.join()
    assert waited.total_end_time - waited.total_start_time >= 0.25
    assert waited.end_time - waited.start_time < 0.25
