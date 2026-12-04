"""Teacher row (Qwen3-0.6B port, To-Do item 7): scores of the Search-R1 7B teacher on exactly the
questions an `evaluate.py ++data.sampling=N` run uses, read from the released test-set
trajectories (no GPU).

evaluate.py samples each eval file with datasets' shuffle(seed=42).select(range(N)); this script
repeats that on data/qa_data and looks the sampled ids up in the teacher's per-question results.

  python teacher_row.py --sampling 1000     # full eval sample
  python teacher_row.py --sampling 200      # Gate 2 smoke sample
"""
import argparse
import json
import os

import numpy as np
from datasets import load_dataset

EVAL_FILES = ["nq/test.jsonl", "triviaqa/test.jsonl", "popqa/test.jsonl", "hotpotqa/dev.jsonl",
              "2wikimultihopqa/dev.jsonl", "musique/dev.jsonl", "bamboogle/test.jsonl"]
TEACHER = "Search-R1_Qwen2.5-7B_qwen3-embedding-0.6b_maxturns_4_topk_3_negk_15_reasoning_steps.json"

p = argparse.ArgumentParser()
p.add_argument("--sampling", type=int, default=1000, help="questions per file, as ++data.sampling")
p.add_argument("--qa-dir", default="data/qa_data")
p.add_argument("--teacher-dir", default="data/reasoning_steps")
p.add_argument("--out", default=None, help="JSON output (default data/runs/teacher/teacher_sampled_N.json)")
args = p.parse_args()
out = args.out or f"data/runs/teacher/teacher_sampled_{args.sampling}.json"

rows = {}
for f in EVAL_FILES:
    ds = load_dataset("json", data_files={"none": os.path.join(args.qa_dir, f)})["none"]
    if args.sampling > 0:
        ds = ds.shuffle(seed=42).select(range(min(args.sampling, len(ds))))
    ids = ds["id"]
    name, split = f.split("/")[0], f.split("/")[1].removesuffix(".jsonl")
    with open(os.path.join(args.teacher_dir, name, split, TEACHER)) as fh:
        teacher = {r["query_id"]: r for r in json.load(fh)["results"]}
    missing = [i for i in ids if i not in teacher]
    if missing:
        raise SystemExit(f"{f}: {len(missing)} sampled ids missing from the teacher file, e.g. {missing[:3]}")
    sel = [teacher[i] for i in ids]
    rows[name] = {
        "n": len(sel),
        "em": float(np.mean([r["em_score"] for r in sel])),
        "f1": float(np.mean([r["f1_score"] for r in sel])),
        "search_success": float(np.mean([bool(r["search_success"]) for r in sel])),
        "avg_retrieval_steps": float(np.mean([len(r["chunk_items"]) for r in sel])),
    }
    del teacher

avg = {k: float(np.mean([r[k] for r in rows.values()])) for k in ("em", "f1", "search_success", "avg_retrieval_steps")}
print(f"Teacher (Search-R1 7B), {args.sampling} sampled questions per file")
print(f"{'dataset':18}{'n':>6}{'EM':>8}{'F1':>8}{'search':>9}{'steps':>7}")
for name, r in rows.items():
    print(f"{name:18}{r['n']:>6}{r['em']:>8.3f}{r['f1']:>8.3f}{r['search_success']:>9.3f}{r['avg_retrieval_steps']:>7.2f}")
print(f"{'average (macro)':18}{'':>6}{avg['em']:>8.3f}{avg['f1']:>8.3f}{avg['search_success']:>9.3f}{avg['avg_retrieval_steps']:>7.2f}")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as fh:
    json.dump({"sampling": args.sampling, "per_dataset": rows, "macro_average": avg}, fh, indent=2)
print(f"wrote {out}")
