"""How many of the teacher's passages a system retrieves, for one evaluate.py output folder.

For each question, compares the passages the system retrieved with those the Search-R1 7B
teacher retrieved (released test-set trajectories), by chunk id (= corpus line):

  overlap_all     share of the teacher's retrieved passages (all steps) that the system also
                  retrieved, at any step. This is the "teacher overlap" in the README tables.
  overlap_first3  share of the teacher's first-step top 3 found in the system's first-step top 3.

    python tools/score_teacher_overlap.py data/runs/main/evaluation_output --sampling 1000

Needs data/reasoning_steps/ (the teacher's trajectories). All 7 eval files must be present
unless --allow-partial is given. Writes teacher_overlap[_sampled_N|_full][_batch_subquery_decoding].json
into the folder.
"""
import argparse
import json
import os
import sys

import numpy as np

from _common import data_path
from eval_files import find_eval_outputs, parse_output_filename, teacher_path

METRICS = ("em", "search_success", "overlap_all", "overlap_first3")


def _ids(steps):
    return [str(c["chunk_id"]) for step in steps for c in step]


def overlap_for_file(path, teacher_dir):
    with open(path) as fh:
        ours = json.load(fh)
    info = parse_output_filename(path)
    with open(teacher_path(teacher_dir, info["dataset"], info["split"])) as fh:
        teacher = {r["query_id"]: r for r in json.load(fh)["results"]}
    all_o, first_o, em = [], [], []
    for r in ours["results"]:
        t = teacher.get(r["query_id"])
        if t is None:
            sys.exit(f"{os.path.basename(path)}: question {r['query_id']!r} is not in the teacher file")
        t_all = set(_ids(t["chunk_items"]))
        if t_all:
            all_o.append(len(t_all & set(_ids(r["chunk_items"]))) / len(t_all))
        if t["chunk_items"] and r["chunk_items"]:
            t3 = {str(c["chunk_id"]) for c in t["chunk_items"][0][:3]}
            o3 = {str(c["chunk_id"]) for c in r["chunk_items"][0][:3]}
            if t3:
                first_o.append(len(t3 & o3) / len(t3))
        em.append(r["em_score"])
    return dict(n=len(ours["results"]), em=float(np.mean(em)),
                search_success=float(ours["avg_search_success_score"]),
                overlap_all=float(np.mean(all_o)) if all_o else float("nan"),
                overlap_first3=float(np.mean(first_o)) if first_o else float("nan"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("eval_dir")
    p.add_argument("--sampling", type=int, default=None,
                   help="only files from this ++data.sampling run (0: runs on the full files)")
    p.add_argument("--teacher-dir", default=data_path("reasoning_steps"))
    p.add_argument("--allow-partial", action="store_true", help="average over the datasets present")
    p.add_argument("--batch-subquery-decoding", action="store_true",
                   help="score the BATCH_LATENT_DECODING=true run (in a latency folder holding both)")
    args = p.parse_args(argv)

    files = find_eval_outputs(args.eval_dir, sampling=args.sampling, require_all=not args.allow_partial,
                              batch_subquery_decoding=args.batch_subquery_decoding)
    if not files:
        sys.exit(f"no eval files in {args.eval_dir}")
    rows = {name: overlap_for_file(f, args.teacher_dir) for name, f in files.items()}

    print(args.eval_dir)
    print(f"{'dataset':18}{'n':>6}{'EM':>8}{'search':>9}{'overlap':>9}{'first3':>8}")
    for n, r in rows.items():
        print(f"{n:18}{r['n']:>6}{r['em']:>8.3f}{r['search_success']:>9.3f}{r['overlap_all']:>9.3f}"
              f"{r['overlap_first3']:>8.3f}")
    avg = {k: float(np.nanmean([r[k] for r in rows.values()])) for k in METRICS}
    print(f"{'average (macro)':18}{'':>6}{avg['em']:>8.3f}{avg['search_success']:>9.3f}"
          f"{avg['overlap_all']:>9.3f}{avg['overlap_first3']:>8.3f}")
    name = "teacher_overlap"
    if args.sampling is not None:
        name += f"_sampled_{args.sampling}" if args.sampling > 0 else "_full"
    if args.batch_subquery_decoding:
        name += "_batch_subquery_decoding"
    out = os.path.join(args.eval_dir, name + ".json")
    with open(out, "w") as fh:
        json.dump({"per_dataset": rows, "macro_average": avg, "datasets": list(rows)}, fh, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
