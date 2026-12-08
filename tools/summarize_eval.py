"""Turn evaluate*.py output folders into the results tables (results/*.csv).

Accuracy runs (evaluation_output/):

    python tools/summarize_eval.py --sampling 1000 \\
        "Control (explicit), final=data/runs/control/evaluation_output" \\
        "LatentRAG-0.6B, final=data/runs/main/evaluation_output" \\
        --teacher-overlap --out results/full_eval

writes results/full_eval_macro.csv and results/full_eval_em_by_dataset.csv, in the format
tools/make_figures.py reads. Columns:

  em, f1, search_success   the eval file's own averages (avg_em_score, ...), per dataset,
                           then the plain mean over the 7 datasets (macro average)
  teacher_overlap          share of the teacher's passages also retrieved (needs
                           data/reasoning_steps/; see tools/score_teacher_overlap.py)
  retrieval_steps          mean number of retrieval rounds per question
  seconds_per_question     avg_time_per_query (wall clock over the whole file / questions)

Latency runs (evaluation_with_step_wise_time_output/), with --latency:

    python tools/summarize_eval.py --latency --sampling 100 \\
        "LatentRAG-0.6B=data/runs/main/evaluation_with_step_wise_time_output" ... --out results/latency

writes results/latency_macro.csv (per-stage seconds) and results/latency_total_by_dataset.csv.
The stage times don't add up exactly to the total: the total is wall-clock time per
question, which also covers bookkeeping and HTTP overhead between stages.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from _common import data_path
from eval_files import DATASETS, find_eval_outputs

LATENCY_FIELDS = [  # csv column, field in the eval file
    ("prefill", "avg_prefill_time"),
    ("thoughts", "avg_thoughts_generation_time"),
    ("queries", "avg_subqueries_generation_time"),
    ("retrieval", "avg_retrieval_time"),
    ("answer", "avg_answer_generation_time"),
    ("decode_latents", "avg_batch_decoding_time"),
]


def _load(path):
    with open(path) as f:
        return json.load(f)


def accuracy_row(files, teacher_dir=None):
    """Per-dataset and macro metrics for one system. files: {dataset: path}."""
    per = {}
    for ds, path in files.items():
        r = _load(path)
        steps = [len(x.get("chunk_items") or []) for x in r["results"]]
        per[ds] = {
            "n": r.get("num_samples", len(r["results"])),
            "em": float(r["avg_em_score"]),
            "f1": float(r["avg_f1_score"]),
            "cover_em": float(r["avg_cover_em_score"]),
            "search_success": float(r["avg_search_success_score"]),
            "retrieval_steps": float(np.mean(steps)) if steps else 0.0,
            "seconds_per_question": float(r.get("avg_time_per_query", float("nan"))),
        }
        if teacher_dir:
            from score_teacher_overlap import overlap_for_file
            per[ds]["teacher_overlap"] = overlap_for_file(path, teacher_dir)["overlap_all"]
    keys = next(iter(per.values())).keys() - {"n"}
    macro = {k: float(np.nanmean([per[d][k] for d in per])) for k in keys}
    return per, macro


def latency_row(files):
    per = {}
    for ds, path in files.items():
        r = _load(path)
        per[ds] = {col: float(r.get(field, 0.0) or 0.0) for col, field in LATENCY_FIELDS}
        per[ds]["total"] = float(r["avg_time_per_query"])
        per[ds]["em"] = float(r["avg_em_score"])
    macro = {k: float(np.mean([per[d][k] for d in per])) for k in next(iter(per.values()))}
    return per, macro


def _fmt(v, digits=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return f"{v:.{digits}f}"


def _write(path, header, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("systems", nargs="+", metavar="LABEL=EVAL_DIR")
    p.add_argument("--sampling", type=int, default=None, help="only files from this ++data.sampling run")
    p.add_argument("--latency", action="store_true", help="step-wise latency outputs")
    p.add_argument("--teacher-overlap", action="store_true", help="also compute teacher overlap")
    p.add_argument("--teacher-dir", default=data_path("reasoning_steps"))
    p.add_argument("--allow-partial", action="store_true", help="average over the datasets present")
    p.add_argument("--out", default=None, help="CSV prefix, e.g. results/full_eval (default: print only)")
    args = p.parse_args(argv)

    systems = []
    for spec in args.systems:
        if "=" not in spec:
            sys.exit(f"expected LABEL=EVAL_DIR, got {spec!r}")
        label, d = spec.split("=", 1)
        systems.append((label, find_eval_outputs(d, sampling=args.sampling, require_all=not args.allow_partial)))

    if args.latency:
        cols = [c for c, _ in LATENCY_FIELDS] + ["total", "em"]
        results = [(label, *latency_row(files)) for label, files in systems]
        print(f"{'system':40}" + "".join(f"{c:>15}" for c in cols))
        for label, _, macro in results:
            print(f"{label:40}" + "".join(f"{macro[c]:>15.3f}" for c in cols))
        if args.out:
            _write(args.out + "_macro.csv", ["system"] + cols,
                   [[label] + [_fmt(m[c]) if m[c] or c in ("total", "em") else "" for c in cols]
                    for label, _, m in results])
            _write(args.out + "_total_by_dataset.csv", ["system"] + DATASETS,
                   [[label] + [_fmt(per[d]["total"]) if d in per else "" for d in DATASETS]
                    for label, per, _ in results])
        return

    teacher_dir = args.teacher_dir if args.teacher_overlap else None
    cols = ["em", "f1", "search_success", "teacher_overlap", "retrieval_steps", "seconds_per_question"]
    results = [(label, *accuracy_row(files, teacher_dir)) for label, files in systems]
    print(f"{'system':40}" + "".join(f"{c:>21}" for c in cols))
    for label, _, macro in results:
        print(f"{label:40}" + "".join(f"{_fmt(macro.get(c)):>21}" for c in cols))
    if args.out:
        _write(args.out + "_macro.csv", ["system"] + cols,
               [[label] + [_fmt(m.get(c), 2 if c in ("retrieval_steps", "seconds_per_question") else 3)
                           for c in cols] for label, _, m in results])
        _write(args.out + "_em_by_dataset.csv", ["system"] + DATASETS,
               [[label] + [_fmt(per[d]["em"]) if d in per else "" for d in DATASETS] for label, per, _ in results])


if __name__ == "__main__":
    main()
