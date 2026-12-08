"""Turn evaluate*.py output folders into the results tables (results/*.csv).

The README's tables and figures are drawn from results/*.csv by tools/make_figures.py, which
looks rows up by these exact system labels:

  accuracy  "Teacher (Search-R1 7B)", "Control, final", "LatentRAG, final", "LatentRAG, step 2,500",
            "LatentRAG, step 1,300", "Ablation, step 2,500", "Ablation, step 1,300",
            "Control, step 2,500", "Control, step 1,300", "Naive RAG", "Direct"
  latency   "LatentRAG", "LatentRAG + decoding to text", "Control", "Naive RAG"

Accuracy runs (each folder is a run's evaluation_output/):

    python tools/summarize_eval.py --sampling 1000 --teacher-overlap --teacher-row --out results/full_eval \\
        "Control, final=data/runs/control/evaluation_output" \\
        "LatentRAG, final=data/runs/main/evaluation_output"

updates results/full_eval_macro.csv and results/full_eval_em_by_dataset.csv. Rows for the labels
given are replaced (or added); every other row stays as it is, so you can rebuild one system at a
time. --replace writes only the given systems. --teacher-row also writes the Teacher row, from the
teacher's released trajectories on the same questions (needs data/qa_data and data/reasoning_steps).
Columns:

  em, f1, search_success   the eval file's own averages (avg_em_score, ...), per dataset, then
                           the plain mean over the 7 datasets (macro average)
  teacher_overlap          share of the teacher's passages also retrieved (--teacher-overlap; see
                           tools/score_teacher_overlap.py)
  retrieval_steps          mean number of search rounds per question
  seconds_per_question     avg_time_per_query (wall clock over the whole file / questions); left
                           blank for runs with batch size > 1 (the baselines), whose time per
                           question isn't comparable with one-at-a-time runs
  A system that retrieved nothing (Direct) gets blank search_success and teacher_overlap.

Latency runs (each folder is a run's evaluation_with_step_wise_time_output/), with --latency:

    python tools/summarize_eval.py --latency --sampling 100 --out results/latency \\
        --decoding-label "LatentRAG + decoding to text" \\
        "LatentRAG=data/runs/main/evaluation_with_step_wise_time_output" \\
        "LatentRAG + decoding to text=data/runs/main/evaluation_with_step_wise_time_output" \\
        "Control=data/runs/control/evaluation_with_step_wise_time_output" \\
        "Naive RAG=data/runs/baselines/few_shot_rag_qwen3-0.6b/evaluation_with_step_wise_time_output"

updates results/latency_macro.csv (per-stage seconds) and results/latency_total_by_dataset.csv.
LatentRAG's runs with and without BATCH_LATENT_DECODING=true share a folder. "LatentRAG + decoding to
text" (and any label named with --decoding-label) reads the files with latent decoding, every other
label the files without.
The stage times don't add up exactly to the total: the total is wall-clock time per question,
which also covers bookkeeping and HTTP time between stages.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from _common import data_path
from eval_files import DATASETS, find_eval_outputs

TEACHER_LABEL = "Teacher (Search-R1 7B)"
# Labels that always read the BATCH_LATENT_DECODING=true run (more can be given with --decoding-label).
DECODING_LABELS = {"LatentRAG + decoding to text"}
ACCURACY_COLS = ["em", "f1", "search_success", "teacher_overlap", "retrieval_steps", "seconds_per_question"]
LATENCY_FIELDS = [  # csv column, field in the eval file
    ("prefill", "avg_prefill_time"),
    ("thoughts", "avg_thoughts_generation_time"),
    ("queries", "avg_subqueries_generation_time"),
    ("retrieval", "avg_retrieval_time"),
    ("answer", "avg_answer_generation_time"),
    ("decode_latents", "avg_batch_decoding_time"),
]
LATENCY_COLS = [c for c, _ in LATENCY_FIELDS] + ["total", "em"]


def _load(path):
    with open(path) as f:
        return json.load(f)


def accuracy_row(files, teacher_dir=None):
    """Per-dataset and macro metrics for one system. files: {dataset: path}."""
    per = {}
    for ds, path in files.items():
        r = _load(path)
        steps = [len(x.get("chunk_items") or []) for x in r["results"]]
        retrieved = any(steps)
        batched = int(r.get("batch_size", 1) or 1) != 1
        per[ds] = {
            "n": r.get("num_samples", len(r["results"])),
            "em": float(r["avg_em_score"]),
            "f1": float(r["avg_f1_score"]),
            "cover_em": float(r["avg_cover_em_score"]),
            "search_success": float(r["avg_search_success_score"]) if retrieved else float("nan"),
            "retrieval_steps": float(np.mean(steps)) if steps else 0.0,
            "seconds_per_question": float("nan") if batched else float(r.get("avg_time_per_query", float("nan"))),
        }
        if teacher_dir and retrieved:
            from score_teacher_overlap import overlap_for_file
            per[ds]["teacher_overlap"] = overlap_for_file(path, teacher_dir)["overlap_all"]
    keys = set().union(*(p.keys() for p in per.values())) - {"n"}
    macro = {}
    for k in keys:
        vals = [per[d].get(k, float("nan")) for d in per]
        macro[k] = float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else float("nan")
    return per, macro


def teacher_accuracy_row(qa_dir, teacher_dir, sampling):
    """The Teacher row, in the same shape as accuracy_row's result."""
    from teacher_row import teacher_scores
    rows, _ = teacher_scores(qa_dir, teacher_dir, sampling)
    per = {d: {"em": r["em"], "f1": r["f1"], "search_success": r["search_success"],
               "retrieval_steps": r["avg_retrieval_steps"]} for d, r in rows.items()}
    macro = {k: float(np.mean([p[k] for p in per.values()])) for k in ("em", "f1", "search_success",
                                                                      "retrieval_steps")}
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


def write_rows(path, header, rows, replace=False):
    """Write rows (lists starting with the system label) to a CSV. Unless replace, an existing file
    keeps its other rows: a row with the same label is replaced in place, a new label is appended."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    existing = []
    if os.path.exists(path) and not replace:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            old_header = next(reader, None)
            if old_header is not None and old_header != header:
                sys.exit(f"{path} has columns {old_header}, expected {header}; use --replace to overwrite it")
            existing = list(reader)
    new = {r[0]: r for r in rows}
    merged = [new.pop(r[0]) if r and r[0] in new else r for r in existing]
    merged += [r for r in rows if r[0] in new]
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(merged)
    print(f"wrote {path} ({len(rows)} row(s) updated, {len(merged)} in all)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("systems", nargs="*", metavar="LABEL=EVAL_DIR")
    p.add_argument("--sampling", type=int, default=None,
                   help="only files from this ++data.sampling run (0: runs on the full files)")
    p.add_argument("--latency", action="store_true", help="step-wise latency outputs")
    p.add_argument("--decoding-label", dest="decoding_labels", action="append", default=[], metavar="LABEL",
                   help="(--latency) a label whose files are the BATCH_LATENT_DECODING=true runs; repeatable")
    p.add_argument("--teacher-overlap", action="store_true", help="also compute teacher overlap")
    p.add_argument("--teacher-row", action="store_true", help="also write the Teacher row (needs --sampling)")
    p.add_argument("--teacher-dir", default=data_path("reasoning_steps"))
    p.add_argument("--qa-dir", default=data_path("qa_data"))
    p.add_argument("--allow-partial", action="store_true", help="average over the datasets present")
    p.add_argument("--out", default=None, help="CSV prefix, e.g. results/full_eval (default: print only)")
    p.add_argument("--replace", action="store_true", help="overwrite the CSVs instead of updating rows in them")
    args = p.parse_args(argv)

    systems = []
    for spec in args.systems:
        if "=" not in spec:
            sys.exit(f"expected LABEL=EVAL_DIR, got {spec!r}")
        label, d = spec.split("=", 1)
        decoding = label in args.decoding_labels or label in DECODING_LABELS
        systems.append((label, find_eval_outputs(d, sampling=args.sampling, require_all=not args.allow_partial,
                                                 batch_subquery_decoding=decoding)))
    unknown = set(args.decoding_labels) - {label for label, _ in systems}
    if unknown:
        sys.exit(f"--decoding-label names labels that aren't given: {sorted(unknown)}")
    if not systems and not args.teacher_row:
        p.error("give at least one LABEL=EVAL_DIR, or --teacher-row")

    if args.latency:
        results = [(label, *latency_row(files)) for label, files in systems]
        print(f"{'system':40}" + "".join(f"{c:>15}" for c in LATENCY_COLS))
        for label, _, macro in results:
            print(f"{label:40}" + "".join(f"{macro[c]:>15.3f}" for c in LATENCY_COLS))
        if args.out:
            write_rows(args.out + "_macro.csv", ["system"] + LATENCY_COLS,
                       [[label] + [_fmt(m[c]) if m[c] or c in ("total", "em") else "" for c in LATENCY_COLS]
                        for label, _, m in results], args.replace)
            write_rows(args.out + "_total_by_dataset.csv", ["system"] + DATASETS,
                       [[label] + [_fmt(per[d]["total"]) if d in per else "" for d in DATASETS]
                        for label, per, _ in results], args.replace)
        return

    teacher_dir = args.teacher_dir if args.teacher_overlap else None
    results = [(label, *accuracy_row(files, teacher_dir)) for label, files in systems]
    if args.teacher_row:
        if args.sampling is None:
            sys.exit("--teacher-row needs --sampling N (the eval runs' ++data.sampling; 0 for the full files)")
        results.insert(0, (TEACHER_LABEL, *teacher_accuracy_row(args.qa_dir, args.teacher_dir,
                                                                max(args.sampling, 0))))
    print(f"{'system':40}" + "".join(f"{c:>21}" for c in ACCURACY_COLS))
    for label, _, macro in results:
        print(f"{label:40}" + "".join(f"{_fmt(macro.get(c)):>21}" for c in ACCURACY_COLS))
    if args.out:
        write_rows(args.out + "_macro.csv", ["system"] + ACCURACY_COLS,
                   [[label] + [_fmt(m.get(c), 2 if c in ("retrieval_steps", "seconds_per_question") else 3)
                               for c in ACCURACY_COLS] for label, _, m in results], args.replace)
        write_rows(args.out + "_em_by_dataset.csv", ["system"] + DATASETS,
                   [[label] + [_fmt(per[d]["em"]) if d in per else "" for d in DATASETS]
                    for label, per, _ in results], args.replace)


if __name__ == "__main__":
    main()
