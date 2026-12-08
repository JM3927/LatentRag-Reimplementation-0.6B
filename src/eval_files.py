"""Eval-set names, question sampling and output file names, in one place.

evaluate.py and evaluate_with_step_wise_time.py use these to pick questions and
name their output files; tools/teacher_row.py, tools/score_teacher_overlap.py and
tools/summarize_eval.py use them to find the same questions and files again.
Keeping both sides here means they can't drift apart.

No heavy imports, so the tools can use it without torch.
"""
import os
import re

# The 7 benchmark files, in the order every table uses.
EVAL_FILES = [
    "nq/test.jsonl",
    "triviaqa/test.jsonl",
    "popqa/test.jsonl",
    "hotpotqa/dev.jsonl",
    "2wikimultihopqa/dev.jsonl",
    "musique/dev.jsonl",
    "bamboogle/test.jsonl",
]
DATASETS = [f.split("/")[0] for f in EVAL_FILES]
DATASET_LABELS = {
    "nq": "NQ", "triviaqa": "TriviaQA", "popqa": "PopQA", "hotpotqa": "HotpotQA",
    "2wikimultihopqa": "2Wiki", "musique": "MuSiQue", "bamboogle": "Bamboogle",
}

# Search-R1 7B teacher trajectories (training data and released test-set runs share the name).
TEACHER_FILE = "Search-R1_Qwen2.5-7B_qwen3-embedding-0.6b_maxturns_4_topk_3_negk_15_reasoning_steps.json"

SAMPLING_SEED = 42


def teacher_path(teacher_dir, dataset, split):
    return os.path.join(teacher_dir, dataset, split, TEACHER_FILE)


def sample_dataset(dataset, sampling):
    """The questions a `++data.sampling=N` run uses: a seed-42 shuffle, then the first N.

    `dataset` is a datasets.Dataset. sampling <= 0 or None keeps every question.
    Because the shuffle doesn't depend on N, a smaller sample is a prefix of a larger one.
    """
    if sampling is None or sampling <= 0:
        return dataset
    n = min(sampling, len(dataset))
    return dataset.shuffle(seed=SAMPLING_SEED).select(range(n))


def output_filename(eval_filepath, *, sampling=None, batch_subquery_decoding=False,
                    batch_size=1, use_vllm=False, debug=False):
    """File name evaluate*.py writes for one eval file, e.g.
    EVAL_sampled_1000_bs1_nq_test.jsonl"""
    prefix = "EVAL"
    if sampling is not None and sampling > 0:
        prefix += f"_sampled_{sampling}"
    if batch_subquery_decoding:
        prefix += "_batch_subquery_decoding"
    prefix += f"_bs{batch_size}"
    if use_vllm:
        prefix += "_use_vllm"
    name = prefix + "_" + eval_filepath.replace("/", "_")
    return f"DEBUG_{name}" if debug else name


_NAME_RE = re.compile(
    r"^EVAL(?:_sampled_(?P<sampling>\d+))?(?P<bsd>_batch_subquery_decoding)?_bs(?P<bs>-?\d+)"
    r"(?P<vllm>_use_vllm)?_(?P<dataset>\w+?)_(?P<split>train|dev|test)\.jsonl$")


def parse_output_filename(name):
    """Inverse of output_filename (without the DEBUG_ prefix). Returns a dict with
    sampling (int or None), batch_subquery_decoding, batch_size, use_vllm, dataset,
    split; or None if `name` isn't an evaluate*.py output file."""
    m = _NAME_RE.match(os.path.basename(name))
    if not m:
        return None
    return {
        "sampling": int(m["sampling"]) if m["sampling"] else None,
        "batch_subquery_decoding": bool(m["bsd"]),
        "batch_size": int(m["bs"]),
        "use_vllm": bool(m["vllm"]),
        "dataset": m["dataset"],
        "split": m["split"],
    }


EXPECTED_SPLIT = {f.split("/")[0]: f.split("/")[1].removesuffix(".jsonl") for f in EVAL_FILES}


def find_eval_outputs(eval_dir, sampling=None, datasets=DATASETS, require_all=True, batch_subquery_decoding=False):
    """Map dataset -> output file in eval_dir.

    Filters:
      sampling                 None: any run; 0: only runs on the full file (no ++data.sampling);
                               N > 0: only ++data.sampling=N runs (-1 counts as 0)
      batch_subquery_decoding  False (default): runs without latent decoding to text; True: only
                               runs with it (BATCH_LATENT_DECODING=true); None: either
    For the 7 eval sets only the eval split counts (e.g. nq/test, not nq/train).

    Exits with a message (SystemExit) when a dataset still has more than one matching file, or,
    with require_all, when one of `datasets` has none. Files that don't look like evaluate*.py
    outputs are listed, never silently dropped.
    """
    if not os.path.isdir(eval_dir):
        raise SystemExit(f"{eval_dir} is not a folder")
    found, ignored = {}, []
    for name in sorted(os.listdir(eval_dir)):
        if not name.endswith(".jsonl"):
            continue
        info = parse_output_filename(name)
        if info is None:
            ignored.append(name)
            continue
        if EXPECTED_SPLIT.get(info["dataset"], info["split"]) != info["split"]:
            continue
        if sampling is not None and info["sampling"] != (sampling if sampling > 0 else None):
            continue
        if batch_subquery_decoding is not None and info["batch_subquery_decoding"] != batch_subquery_decoding:
            continue
        found.setdefault(info["dataset"], []).append(os.path.join(eval_dir, name))
    dupes = {d: fs for d, fs in found.items() if len(fs) > 1}
    if dupes:
        listing = "\n".join("  " + os.path.basename(f) for fs in dupes.values() for f in fs)
        infos = [parse_output_filename(f) for fs in dupes.values() for f in fs]
        differ = [k for k in ("sampling", "batch_size", "use_vllm") if len({i[k] for i in infos}) > 1]
        advice = []
        if "sampling" in differ:
            advice.append("pick one run with --sampling N (0 = the full files)")
        if "batch_size" in differ or "use_vllm" in differ:
            advice.append("runs that differ in batch size or vLLM use can't be told apart here: "
                          "move one of them to another folder")
        raise SystemExit(f"{eval_dir}: more than one eval file per dataset (they differ in "
                         f"{', '.join(differ) or 'name only'}); {'; '.join(advice) or 'remove the extra files'}:"
                         f"\n{listing}")
    missing = [d for d in datasets if d not in found]
    if require_all and missing:
        what = []
        if sampling is not None:
            what.append(f"sampling {sampling}" if sampling else "no sampling")
        if batch_subquery_decoding is not None:
            what.append(("with" if batch_subquery_decoding else "without") + " batch_subquery_decoding")
        raise SystemExit(f"{eval_dir}: no eval file for {', '.join(missing)}"
                         f"{' (' + ', '.join(what) + ')' if what else ''}. "
                         f"Finish the run, or pass --allow-partial to average over what's there.")
    if ignored:
        print(f"note: ignored {len(ignored)} file(s) in {eval_dir} that aren't eval outputs: "
              f"{', '.join(ignored[:5])}{' ...' if len(ignored) > 5 else ''}")
    order = [d for d in datasets if d in found] + sorted(d for d in found if d not in datasets)
    return {d: found[d][0] for d in order}
