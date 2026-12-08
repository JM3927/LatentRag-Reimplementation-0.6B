"""Scores of the Search-R1 7B teacher on exactly the questions an eval run uses.

Reads the teacher's released test-set trajectories (data/reasoning_steps/, no GPU) and
picks the questions `++data.sampling=N` picks, with the same sampling function evaluate.py
uses (src/eval_files.py).

    python tools/teacher_row.py --sampling 1000     # full-eval sample
    python tools/teacher_row.py --sampling 200      # Gate 2 sample

Writes data/runs/teacher/teacher_sampled_N.json.
"""
import argparse
import json
import os
import sys

import numpy as np

from _common import data_path
from eval_files import DATASETS, EVAL_FILES, sample_dataset, teacher_path

METRICS = ("em", "f1", "search_success", "avg_retrieval_steps")


def teacher_scores(qa_dir, teacher_dir, sampling):
    from datasets import load_dataset
    rows = {}
    for f in EVAL_FILES:
        ds = load_dataset("json", data_files={"none": os.path.join(qa_dir, f)})["none"]
        ids = sample_dataset(ds, sampling)["id"]
        name, split = f.split("/")[0], f.split("/")[1].removesuffix(".jsonl")
        with open(teacher_path(teacher_dir, name, split)) as fh:
            teacher = {r["query_id"]: r for r in json.load(fh)["results"]}
        missing = [i for i in ids if i not in teacher]
        if missing:
            sys.exit(f"{f}: {len(missing)} sampled ids missing from the teacher file, e.g. {missing[:3]}")
        sel = [teacher[i] for i in ids]
        rows[name] = {
            "n": len(sel),
            "em": float(np.mean([r["em_score"] for r in sel])),
            "f1": float(np.mean([r["f1_score"] for r in sel])),
            "search_success": float(np.mean([bool(r["search_success"]) for r in sel])),
            "avg_retrieval_steps": float(np.mean([len(r["chunk_items"]) for r in sel])),
        }
    avg = {k: float(np.mean([r[k] for r in rows.values()])) for k in METRICS}
    return rows, avg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sampling", type=int, default=1000, help="questions per file, as ++data.sampling")
    p.add_argument("--qa-dir", default=data_path("qa_data"))
    p.add_argument("--teacher-dir", default=data_path("reasoning_steps"))
    p.add_argument("--out", default=None, help="JSON output (default data/runs/teacher/teacher_sampled_N.json)")
    args = p.parse_args(argv)
    out = args.out or data_path("runs", "teacher", f"teacher_sampled_{args.sampling}.json")

    rows, avg = teacher_scores(args.qa_dir, args.teacher_dir, args.sampling)
    print(f"Teacher (Search-R1 7B), {args.sampling} sampled questions per file")
    print(f"{'dataset':18}{'n':>6}{'EM':>8}{'F1':>8}{'search':>9}{'steps':>7}")
    for name in DATASETS:
        r = rows[name]
        print(f"{name:18}{r['n']:>6}{r['em']:>8.3f}{r['f1']:>8.3f}{r['search_success']:>9.3f}"
              f"{r['avg_retrieval_steps']:>7.2f}")
    print(f"{'average (macro)':18}{'':>6}{avg['em']:>8.3f}{avg['f1']:>8.3f}{avg['search_success']:>9.3f}"
          f"{avg['avg_retrieval_steps']:>7.2f}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"sampling": args.sampling, "per_dataset": rows, "macro_average": avg}, fh, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
