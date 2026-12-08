"""tools/teacher_row.py, tools/score_teacher_overlap.py and tools/summarize_eval.py on fake eval output."""
import csv
import json

import pytest

import score_teacher_overlap
import summarize_eval
import teacher_row
from eval_files import DATASETS, EVAL_FILES, output_filename, sample_dataset, teacher_path

pytest.importorskip("datasets")


def _chunks(*ids):
    return [[{"chunk_id": str(c), "text": "t"} for c in step] for step in ids]


@pytest.fixture
def fake_runs(tmp_path):
    """qa files, teacher trajectories, and one system's eval output for all 7 eval files."""
    from datasets import Dataset
    qa, teach, ev = tmp_path / "qa", tmp_path / "teacher", tmp_path / "run" / "evaluation_output"
    ev.mkdir(parents=True)
    for f in EVAL_FILES:
        name, split = f.split("/")[0], f.split("/")[1][:-6]
        (qa / name).mkdir(parents=True)
        ids = [f"{name}_{i}" for i in range(30)]
        (qa / f).write_text("\n".join(json.dumps({"id": i, "question": "q", "golden_answers": ["a"]}) for i in ids))
        teacher = [{"query_id": i, "em_score": float(k % 2), "f1_score": 0.5, "search_success": True,
                    "chunk_items": _chunks([1, 2, 3], [4, 5, 6])} for k, i in enumerate(ids)]
        (teach / name / split).mkdir(parents=True)
        with open(teacher_path(str(teach), name, split), "w") as fh:
            json.dump({"results": teacher}, fh)
        picked = sample_dataset(Dataset.from_dict({"id": ids}), 10)["id"]
        results = [{"query_id": i, "em_score": 1.0, "chunk_items": _chunks([1, 2, 9], [4])} for i in picked]
        out = {"avg_em_score": 1.0, "avg_f1_score": 0.8, "avg_cover_em_score": 1.0,
               "avg_search_success_score": 0.5, "avg_time_per_query": 0.4, "num_samples": 10,
               "avg_prefill_time": 0.05, "avg_thoughts_generation_time": 0.1, "avg_subqueries_generation_time": 0.06,
               "avg_retrieval_time": 0.09, "avg_answer_generation_time": 0.05, "avg_batch_decoding_time": 0.0,
               "results": results}
        (ev / output_filename(f, sampling=10)).write_text(json.dumps(out))
    return qa, teach, ev


def test_teacher_row_uses_the_eval_sample(fake_runs):
    qa, teach, _ = fake_runs
    rows, avg = teacher_row.teacher_scores(str(qa), str(teach), 10)
    assert list(rows) == DATASETS and all(r["n"] == 10 for r in rows.values())
    assert avg["avg_retrieval_steps"] == 2.0 and avg["search_success"] == 1.0


def test_teacher_overlap(fake_runs, tmp_path):
    _, teach, ev = fake_runs
    score_teacher_overlap.main([str(ev), "--sampling", "10", "--teacher-dir", str(teach)])
    out = json.loads((ev / "teacher_overlap_sampled_10.json").read_text())
    # teacher retrieved {1..6}; the system {1, 2, 9, 4}: 3 of 6 at any step, 2 of the first-step top 3
    assert out["macro_average"]["overlap_all"] == pytest.approx(0.5)
    assert out["macro_average"]["overlap_first3"] == pytest.approx(2 / 3)
    assert out["datasets"] == DATASETS
    (ev / output_filename("nq/test.jsonl", sampling=10)).unlink()
    with pytest.raises(SystemExit, match="no eval file for nq"):
        score_teacher_overlap.main([str(ev), "--sampling", "10", "--teacher-dir", str(teach)])


def test_summarize_eval_writes_the_results_csvs(fake_runs, tmp_path):
    _, teach, ev = fake_runs
    prefix = tmp_path / "results" / "full_eval"
    summarize_eval.main([f"Sys A={ev}", "--sampling", "10", "--teacher-overlap", "--teacher-dir", str(teach),
                         "--out", str(prefix)])
    with open(str(prefix) + "_macro.csv") as f:
        row = next(csv.DictReader(f))
    assert row == {"system": "Sys A", "em": "1.000", "f1": "0.800", "search_success": "0.500",
                   "teacher_overlap": "0.500", "retrieval_steps": "2.00", "seconds_per_question": "0.40"}
    with open(str(prefix) + "_em_by_dataset.csv") as f:
        assert next(csv.reader(f)) == ["system"] + DATASETS

    lat = tmp_path / "results" / "latency"
    summarize_eval.main([f"Sys A={ev}", "--latency", "--sampling", "10", "--out", str(lat)])
    with open(str(lat) + "_macro.csv") as f:
        row = next(csv.DictReader(f))
    assert row["thoughts"] == "0.100" and row["decode_latents"] == "" and row["total"] == "0.400"


def test_summarize_eval_columns_match_what_make_figures_reads():
    import make_figures
    for name, prefix_cols in [("full_eval_macro.csv", ["system", "em", "f1", "search_success", "teacher_overlap",
                                                       "retrieval_steps", "seconds_per_question"]),
                              ("full_eval_em_by_dataset.csv", ["system"] + DATASETS),
                              ("latency_macro.csv", ["system", "prefill", "thoughts", "queries", "retrieval",
                                                     "answer", "decode_latents", "total", "em"]),
                              ("latency_total_by_dataset.csv", ["system"] + DATASETS)]:
        assert list(make_figures.read_csv(name)[0]) == prefix_cols, name
