import itertools
import json
import os

import pytest

from eval_files import (DATASETS, EVAL_FILES, find_eval_outputs, output_filename, parse_output_filename,
                        sample_dataset)


def test_output_filename_round_trips_every_option():
    for f, sampling, bsd, bs, vllm in itertools.product(
            EVAL_FILES, [None, -1, 100, 1000], [False, True], [1, 8, 32, -1], [False, True]):
        name = output_filename(f, sampling=sampling, batch_subquery_decoding=bsd, batch_size=bs, use_vllm=vllm)
        info = parse_output_filename(name)
        assert info is not None, name
        assert info["dataset"] == f.split("/")[0]
        assert info["split"] == f.split("/")[1].removesuffix(".jsonl")
        assert info["sampling"] == (sampling if sampling and sampling > 0 else None)
        assert (info["batch_subquery_decoding"], info["batch_size"], info["use_vllm"]) == (bsd, bs, vllm)


def test_output_filename_matches_the_names_in_the_readme():
    assert output_filename("nq/test.jsonl", sampling=1000, batch_size=1) == "EVAL_sampled_1000_bs1_nq_test.jsonl"
    assert output_filename("2wikimultihopqa/dev.jsonl", sampling=-1, batch_size=8, debug=True) == \
        "DEBUG_EVAL_bs8_2wikimultihopqa_dev.jsonl"
    assert parse_output_filename("DEBUG_EVAL_bs8_nq_test.jsonl") is None
    assert parse_output_filename("teacher_overlap_sampled_1000.json") is None


def test_sample_dataset_is_what_evaluate_py_did():
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_dict({"id": [f"q{i}" for i in range(500)]})
    old = ds.shuffle(seed=42).select(range(200))           # the inline code evaluate.py used to have
    assert sample_dataset(ds, 200)["id"] == old["id"]
    assert sample_dataset(ds, 50)["id"] == old["id"][:50]   # smaller samples are prefixes
    assert len(sample_dataset(ds, 10_000)) == 500
    assert sample_dataset(ds, -1) is ds and sample_dataset(ds, None) is ds


def _touch(d, name):
    (d / name).write_text(json.dumps({"results": []}))


def test_find_eval_outputs(tmp_path, capsys):
    for f in EVAL_FILES:
        _touch(tmp_path, output_filename(f, sampling=1000))
    _touch(tmp_path, "notes.jsonl")
    found = find_eval_outputs(str(tmp_path), sampling=1000)
    assert list(found) == DATASETS
    assert "notes.jsonl" in capsys.readouterr().out          # listed, not silently dropped

    _touch(tmp_path, output_filename("nq/test.jsonl", sampling=200))
    with pytest.raises(SystemExit, match="more than one"):
        find_eval_outputs(str(tmp_path))                     # 200 and 1000 both match without --sampling
    assert list(find_eval_outputs(str(tmp_path), sampling=200, require_all=False)) == ["nq"]
    with pytest.raises(SystemExit, match="no eval file for triviaqa"):
        find_eval_outputs(str(tmp_path), sampling=200)


def test_find_eval_outputs_filters(tmp_path):
    for f in EVAL_FILES:
        _touch(tmp_path, output_filename(f, sampling=-1))                          # full test set
        _touch(tmp_path, output_filename(f, sampling=1000))
        _touch(tmp_path, output_filename(f, sampling=1000, batch_subquery_decoding=True))
    _touch(tmp_path, "EVAL_bs1_nq_train.jsonl")                                     # not an eval split
    full = find_eval_outputs(str(tmp_path), sampling=0)
    assert os.path.basename(full["nq"]) == "EVAL_bs1_nq_test.jsonl"
    assert find_eval_outputs(str(tmp_path), sampling=-1) == full
    plain = find_eval_outputs(str(tmp_path), sampling=1000)                       # decoding runs left out
    assert os.path.basename(plain["nq"]) == "EVAL_sampled_1000_bs1_nq_test.jsonl"
    dec = find_eval_outputs(str(tmp_path), sampling=1000, batch_subquery_decoding=True)
    assert "batch_subquery_decoding" in os.path.basename(dec["nq"])
    with pytest.raises(SystemExit, match="more than one"):
        find_eval_outputs(str(tmp_path), sampling=1000, batch_subquery_decoding=None)
