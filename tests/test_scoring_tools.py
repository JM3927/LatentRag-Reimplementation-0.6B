"""tools/teacher_row.py, tools/score_teacher_overlap.py and tools/summarize_eval.py on fake eval output,
and the README's rebuild path: summarize_eval -> results/*.csv -> make_figures."""
import csv
import json
import os
import shutil

import pytest

import make_figures
import score_teacher_overlap
import summarize_eval
import teacher_row
from eval_files import DATASETS, EVAL_FILES, output_filename, teacher_path

datasets = pytest.importorskip("datasets")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_QUESTIONS, SAMPLING = 30, 10


def _chunks(*ids):
    return [[{"chunk_id": str(c), "text": "t"} for c in step] for step in ids]


def _eval_output(results, em=1.0, **extra):
    out = {"avg_em_score": em, "avg_f1_score": 0.8, "avg_cover_em_score": 1.0, "avg_search_success_score": 0.5,
           "avg_time_per_query": 0.4, "num_samples": len(results), "avg_prefill_time": 0.05,
           "avg_thoughts_generation_time": 0.1, "avg_subqueries_generation_time": 0.06, "avg_retrieval_time": 0.09,
           "avg_answer_generation_time": 0.05, "avg_batch_decoding_time": 0.0, "results": results}
    out.update(extra)
    return out


@pytest.fixture
def fake_runs(tmp_path):
    """qa files, teacher trajectories, and one system's eval output for all 7 eval files. The teacher
    is right only on question 0..9 of each file (in file order), so a tool that took the first N
    questions instead of evaluate.py's seed-42 sample would get a different score."""
    qa, teach, ev = tmp_path / "qa", tmp_path / "teacher", tmp_path / "run" / "evaluation_output"
    ev.mkdir(parents=True)
    sampled = {}
    for f in EVAL_FILES:
        name, split = f.split("/")[0], f.split("/")[1][:-6]
        (qa / name).mkdir(parents=True)
        ids = [f"{name}_{i}" for i in range(N_QUESTIONS)]
        (qa / f).write_text("\n".join(json.dumps({"id": i, "question": "q", "golden_answers": ["a"]}) for i in ids))
        teacher = [{"query_id": i, "em_score": float(k < 10), "f1_score": 0.5, "search_success": True,
                    "chunk_items": _chunks([1, 2, 3], [4, 5, 6])} for k, i in enumerate(ids)]
        (teach / name / split).mkdir(parents=True)
        with open(teacher_path(str(teach), name, split), "w") as fh:
            json.dump({"results": teacher}, fh)
        # what evaluate.py does with ++data.sampling=10, written out literally
        sampled[name] = datasets.Dataset.from_dict({"id": ids}).shuffle(seed=42).select(range(SAMPLING))["id"]
        results = [{"query_id": i, "em_score": 1.0, "chunk_items": _chunks([1, 2, 9], [4])} for i in sampled[name]]
        (ev / output_filename(f, sampling=SAMPLING)).write_text(json.dumps(_eval_output(results)))
    return qa, teach, ev, sampled


def test_teacher_row_scores_the_questions_evaluate_py_picks(fake_runs):
    qa, teach, _, sampled = fake_runs
    rows, avg = teacher_row.teacher_scores(str(qa), str(teach), SAMPLING)
    assert list(rows) == DATASETS and all(r["n"] == SAMPLING for r in rows.values())
    for name, ids in sampled.items():
        expected = sum(int(i.rsplit("_", 1)[1]) < 10 for i in ids) / SAMPLING
        assert rows[name]["em"] == pytest.approx(expected)
    assert any(rows[n]["em"] != 1.0 for n in rows)        # the first 10 questions would all score 1.0
    assert avg["avg_retrieval_steps"] == 2.0 and avg["search_success"] == 1.0


def test_teacher_overlap(fake_runs):
    _, teach, ev, _ = fake_runs
    score_teacher_overlap.main([str(ev), "--sampling", str(SAMPLING), "--teacher-dir", str(teach)])
    out = json.loads((ev / f"teacher_overlap_sampled_{SAMPLING}.json").read_text())
    # teacher retrieved {1..6}; the system {1, 2, 9, 4}: 3 of 6 at any step, 2 of the first-step top 3
    assert out["macro_average"]["overlap_all"] == pytest.approx(0.5)
    assert out["macro_average"]["overlap_first3"] == pytest.approx(2 / 3)
    assert out["datasets"] == DATASETS
    (ev / output_filename("nq/test.jsonl", sampling=SAMPLING)).unlink()
    with pytest.raises(SystemExit, match="no eval file for nq"):
        score_teacher_overlap.main([str(ev), "--sampling", str(SAMPLING), "--teacher-dir", str(teach)])


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _header(path):
    with open(path, newline="") as f:
        return next(csv.reader(f))


def test_rebuild_keeps_other_rows_and_feeds_make_figures(fake_runs, tmp_path, monkeypatch):
    """The README's rebuild: update a few systems in a copy of results/, then draw from it."""
    qa, teach, ev, _ = fake_runs
    results = tmp_path / "results"
    shutil.copytree(os.path.join(REPO, "results"), results)
    before = {r["system"]: r for r in _rows(results / "full_eval_macro.csv")}
    summarize_eval.main([f"LatentRAG, final={ev}", "--sampling", str(SAMPLING), "--teacher-overlap",
                         "--teacher-dir", str(teach), "--teacher-row", "--qa-dir", str(qa),
                         "--out", str(results / "full_eval")])
    after = {r["system"]: r for r in _rows(results / "full_eval_macro.csv")}
    assert list(after) == list(before)                                   # same rows, same order
    assert after["LatentRAG, final"] == {"system": "LatentRAG, final", "em": "1.000", "f1": "0.800",
                                         "search_success": "0.500", "teacher_overlap": "0.500",
                                         "retrieval_steps": "2.00", "seconds_per_question": "0.40"}
    assert after["Teacher (Search-R1 7B)"]["retrieval_steps"] == "2.00"  # recomputed from the fake teacher
    assert after["Control, final"] == before["Control, final"]           # untouched
    for name in ("full_eval_macro.csv", "full_eval_em_by_dataset.csv"):
        assert _header(results / name) == _header(os.path.join(REPO, "results", name))

    monkeypatch.setattr(make_figures, "RESULTS", str(results))
    assert "| **LatentRAG, final** | 1.000 |" in make_figures.tables()["full_eval_macro"]
    made = make_figures.draw(out_dir=str(tmp_path / "figs"))
    assert sorted(made) == sorted(make_figures.FIGURES)


def test_latency_runs_with_and_without_decoding_share_a_folder(fake_runs, tmp_path, monkeypatch):
    _, _, ev, _ = fake_runs
    lat = tmp_path / "lat"
    lat.mkdir()
    for f in EVAL_FILES:   # both LatentRAG latency runs land in one evaluation_with_step_wise_time_output/
        (lat / output_filename(f, sampling=100)).write_text(json.dumps(_eval_output([], em=0.37)))
        (lat / output_filename(f, sampling=100, batch_subquery_decoding=True)).write_text(
            json.dumps(_eval_output([], em=0.37, avg_batch_decoding_time=0.55, avg_time_per_query=0.95)))
    results = tmp_path / "results"
    shutil.copytree(os.path.join(REPO, "results"), results)
    summarize_eval.main(["--latency", "--sampling", "100", "--out", str(results / "latency"),
                         "--decoding-label", "LatentRAG + decoding to text",
                         f"LatentRAG={lat}", f"LatentRAG + decoding to text={lat}"])
    rows = {r["system"]: r for r in _rows(results / "latency_macro.csv")}
    assert rows["LatentRAG"]["decode_latents"] == "" and rows["LatentRAG"]["total"] == "0.400"
    assert rows["LatentRAG + decoding to text"]["decode_latents"] == "0.550"
    assert rows["LatentRAG + decoding to text"]["total"] == "0.950"
    assert list(rows)[2:] == ["Control", "Naive RAG"]                    # kept
    for name in ("latency_macro.csv", "latency_total_by_dataset.csv"):
        assert _header(results / name) == _header(os.path.join(REPO, "results", name))
    monkeypatch.setattr(make_figures, "RESULTS", str(results))
    make_figures.draw(["latency_breakdown"], out_dir=str(tmp_path / "figs"))


def test_replace_and_label_errors(fake_runs, tmp_path, monkeypatch):
    _, _, ev, _ = fake_runs
    prefix = tmp_path / "out" / "full_eval"
    summarize_eval.main([f"Sys A={ev}", "--sampling", str(SAMPLING), "--out", str(prefix), "--replace"])
    assert [r["system"] for r in _rows(str(prefix) + "_macro.csv")] == ["Sys A"]
    with pytest.raises(SystemExit, match="aren't given"):
        summarize_eval.main([f"Sys A={ev}", "--decoding-label", "Sys B"])
    monkeypatch.setattr(make_figures, "RESULTS", str(tmp_path / "out"))
    shutil.copy(os.path.join(REPO, "results", "latency_macro.csv"), tmp_path / "out")
    with pytest.raises(SystemExit, match="no row for"):                   # a clear message, not a KeyError
        make_figures.draw(["accuracy_vs_latency"], out_dir=str(tmp_path / "figs"))
