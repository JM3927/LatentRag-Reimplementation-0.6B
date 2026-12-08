"""List the teacher trajectory files and the teacher's exact match on each.

    python tools/check_trajectories.py           # test/dev files
    python tools/check_trajectories.py train     # train files
"""
import argparse
import glob
import json
import os

from _common import data_path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("split", nargs="?", default="test", choices=["test", "train"],
                   help="test = test and dev files")
    p.add_argument("--src", default=data_path("reasoning_steps"))
    args = p.parse_args(argv)

    splits = ["train"] if args.split == "train" else ["test", "dev"]
    files = sorted(f for s in splits for f in glob.glob(os.path.join(args.src, "*", s, "*.json")))
    if not files:
        print(f"No {args.split} trajectory files under {args.src}")
        return
    results = []
    for f in files:
        with open(f) as fh:
            results = json.load(fh)["results"]
        correct = sum(1 for x in results if x.get("em_score") == 1.0)
        em = correct / len(results) if results else float("nan")
        print(f"{os.path.relpath(f, args.src)}: {len(results)} questions, teacher EM {em:.4f}")
    if results:
        print("fields:", sorted(results[0].keys()))


if __name__ == "__main__":
    main()
