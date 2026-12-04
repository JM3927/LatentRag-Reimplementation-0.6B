"""Teacher overlap for an evaluate.py output folder (Qwen3-0.6B port; Gate 2 and To-Do item 8).

For each question, compares the passages a system retrieved with those the Search-R1 7B teacher
retrieved (released test-set trajectories), by chunk id (= corpus line):
  - overlap_all:    share of the teacher's retrieved passages (all steps) that the system also retrieved
  - overlap_first3: share of the teacher's first-step top 3 found in the system's first-step top 3

  python score_teacher_overlap.py data/runs/main/checkpoint-1300/evaluation_output [--sampling 200]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

TEACHER = "Search-R1_Qwen2.5-7B_qwen3-embedding-0.6b_maxturns_4_topk_3_negk_15_reasoning_steps.json"
ORDER = ["nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle"]

p = argparse.ArgumentParser()
p.add_argument("eval_dir")
p.add_argument("--sampling", type=int, default=None, help="only files from this ++data.sampling run")
p.add_argument("--teacher-dir", default="data/reasoning_steps")
args = p.parse_args()

pat = f"EVAL_sampled_{args.sampling}_*" if args.sampling else "EVAL_*"
files = sorted(glob.glob(os.path.join(args.eval_dir, pat)))
if not files:
    raise SystemExit(f"no {pat} files in {args.eval_dir}")


def ids(steps):
    return [str(c["chunk_id"]) for step in steps for c in step]


by_dataset = {}
for f in files:
    m = re.search(r"_bs-?\d+(?:_use_vllm)?_(\w+?)_(test|dev)\.jsonl$", os.path.basename(f))
    if m:
        by_dataset.setdefault((m.group(1), m.group(2)), []).append(f)
dupes = {k: v for k, v in by_dataset.items() if len(v) > 1}
if dupes:
    raise SystemExit("more than one eval file per dataset; pass --sampling N to pick one run:\n"
                     + "\n".join(os.path.basename(f) for v in dupes.values() for f in v))

rows = {}
for (name, split), (f,) in by_dataset.items():
    ours = json.load(open(f))
    with open(os.path.join(args.teacher_dir, name, split, TEACHER)) as fh:
        teacher = {r["query_id"]: r for r in json.load(fh)["results"]}
    all_o, first_o, em = [], [], []
    for r in ours["results"]:
        t = teacher[r["query_id"]]
        t_all = set(ids(t["chunk_items"]))
        if t_all:
            all_o.append(len(t_all & set(ids(r["chunk_items"]))) / len(t_all))
        if t["chunk_items"] and r["chunk_items"]:
            t3 = {str(c["chunk_id"]) for c in t["chunk_items"][0][:3]}
            o3 = {str(c["chunk_id"]) for c in r["chunk_items"][0][:3]}
            first_o.append(len(t3 & o3) / len(t3))
        em.append(r["em_score"])
    rows[name] = dict(n=len(ours["results"]), em=float(np.mean(em)),
                      search_success=float(ours["avg_search_success_score"]),
                      overlap_all=float(np.mean(all_o)) if all_o else float("nan"),
                      overlap_first3=float(np.mean(first_o)) if first_o else float("nan"))
    del teacher

names = [n for n in ORDER if n in rows] + [n for n in rows if n not in ORDER]
print(f"{args.eval_dir}")
print(f"{'dataset':18}{'n':>6}{'EM':>8}{'search':>9}{'overlap':>9}{'first3':>8}")
for n in names:
    r = rows[n]
    print(f"{n:18}{r['n']:>6}{r['em']:>8.3f}{r['search_success']:>9.3f}{r['overlap_all']:>9.3f}{r['overlap_first3']:>8.3f}")
avg = {k: float(np.nanmean([rows[n][k] for n in names])) for k in ("em", "search_success", "overlap_all", "overlap_first3")}
print(f"{'average (macro)':18}{'':>6}{avg['em']:>8.3f}{avg['search_success']:>9.3f}{avg['overlap_all']:>9.3f}{avg['overlap_first3']:>8.3f}")
out = os.path.join(args.eval_dir, f"teacher_overlap{'_sampled_' + str(args.sampling) if args.sampling else ''}.json")
json.dump({"per_dataset": rows, "macro_average": avg}, open(out, "w"), indent=2)
print(f"wrote {out}")
