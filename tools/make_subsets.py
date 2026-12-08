"""Cut the ~20k-trajectory training subset from the released Search-R1 trajectories.

For each train file (NQ and HotpotQA), keeps the trajectories the teacher got right
(exact match 1.0) that are well formed, and samples 10,250 of them (seed 42). Passage
text missing from a trajectory is filled in from the corpus. One file is held in memory
at a time, so RAM stays under 32 GB.

By default it also writes every correct, well-formed trajectory to data/reasoning_steps_correct/
(for a full-data run); --no-full skips that.

    python tools/make_subsets.py --no-full     # what we trained on
    python tools/make_subsets.py               # also the full correct-only copy

dataset.py later holds out 256 of the subset's trajectories for evaluation during training.
"""
import argparse
import gc
import glob
import json
import os
import random
import sys

from _common import data_path
from eval_files import TEACHER_FILE

REQUIRED = ["query", "thoughts", "subqueries", "answer", "chunk_items",
            "hard_neg_chunk_items", "em_score", "force_answer"]


def well_formed(x):
    """Same invariant dataset.py asserts: one more thought than subqueries, one passage
    group per subquery."""
    if any(k not in x for k in REQUIRED):
        return False
    subs = [s for s in x["subqueries"] if s is not None]
    return len(x["thoughts"]) - 1 == len(subs) == len(x["chunk_items"])


def _chunks(items):
    for x in items:
        for group in x["chunk_items"] + x["hard_neg_chunk_items"]:
            yield from group


def missing_text(items):
    return sum(1 for c in _chunks(items) if not c.get("text"))


def fill_text(items, corpus):
    """Fill missing passage text by streaming the corpus once (never loads it whole)."""
    need = {str(c["chunk_id"]) for c in _chunks(items) if not c.get("text")}
    print(f"  filling text for {len(need):,} passages from {corpus}")
    found = {}
    with open(corpus) as fh:
        for line in fh:
            obj = json.loads(line)
            if str(obj["id"]) in need:
                found[str(obj["id"])] = obj["contents"]
    absent = need - set(found)
    if absent:
        raise SystemExit(f"{len(absent):,} passage ids are not in {corpus}, e.g. {sorted(absent)[:5]}; "
                         f"is it the wiki-18 corpus the trajectories were made with?")
    for c in _chunks(items):
        if not c.get("text"):
            c["text"] = found[str(c["chunk_id"])]


def write(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"results": results}, fh)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", default=data_path("reasoning_steps"),
                   help="released trajectories (<dataset>/train/<file>.json)")
    p.add_argument("--name", default="*.json",
                   help="trajectory files to read in each train folder (glob). The default, every file, is "
                        f"what we ran; training reads only {TEACHER_FILE.split('_qwen3')[0]}_*, so "
                        f"--name '{TEACHER_FILE}' skips files it would never use")
    p.add_argument("--per-file", type=int, default=10250, help="trajectories sampled per train file")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corpus", default=data_path("corpus", "wiki18_100w.jsonl"))
    p.add_argument("--no-full", action="store_true", help="don't write the full correct-only copy")
    args = p.parse_args(argv)

    src = os.path.normpath(args.src)          # a trailing slash would put the output inside src
    subset_dir = src + "_subset20k"
    full_dir = src + "_correct"
    files = sorted(glob.glob(os.path.join(src, "*", "train", args.name)))
    if not files:
        sys.exit(f"No {args.name} under {src}/*/train/")

    for f in files:
        rel = os.path.relpath(f, src)
        with open(f) as fh:
            data = json.load(fh)["results"]
        correct = [x for x in data if x.get("em_score") == 1.0 and well_formed(x)]
        del data
        gc.collect()
        print(f"{rel}: {len(correct):,} correct, well-formed trajectories")

        rng = random.Random(args.seed)
        subset = rng.sample(correct, min(args.per_file, len(correct)))
        if missing_text(subset):
            fill_text(subset, args.corpus)
        write(subset, os.path.join(subset_dir, rel))
        print(f"  wrote {len(subset):,} to {os.path.join(subset_dir, rel)}")

        if not args.no_full:
            if missing_text(correct):
                fill_text(correct, args.corpus)
            write(correct, os.path.join(full_dir, rel))
            print(f"  wrote {len(correct):,} to {os.path.join(full_dir, rel)}")
        del correct, subset
        gc.collect()
    print("done")


if __name__ == "__main__":
    main()
