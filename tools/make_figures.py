"""Draw the README figures and print the README tables from the numbers in results/.

    python tools/make_figures.py            # writes assets/port/*.png
    python tools/make_figures.py --tables   # prints the Markdown tables used in README.md

results/*.csv hold the numbers reported in README.md (from data/runs/ on the training
machine; tools/summarize_eval.py regenerates the eval ones). Edit a CSV, rerun this script,
paste the tables, and the README and figures stay in step; tests/test_results.py checks it.
Needs only matplotlib and numpy.
"""
import argparse
import csv
import os

from _common import REPO_ROOT

RESULTS = os.path.join(REPO_ROOT, "results")
ASSETS = os.path.join(REPO_ROOT, "assets", "port")

DATASET_COLS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle"]
DATASET_NAMES = ["NQ", "TriviaQA", "PopQA", "HotpotQA", "2Wiki", "MuSiQue", "Bamboogle"]

# One colour per system, used in every figure.
COLORS = {
    "LatentRAG": "#257de0",
    "Control": "#e8622a",
    "Naive RAG": "#00a888",
    "Teacher": "#7a7a7a",
    "Ablation": "#6a4ce2",
}
GREY = "#666666"
STAGES = [  # (csv column, label, colour)
    ("prefill", "Read prompt", "#c8c8c8"),
    ("thoughts", "Thoughts", "#e8622a"),
    ("queries", "Search queries", "#f2a600"),
    ("retrieval", "Retrieval", "#00a888"),
    ("answer", "Answer", "#8c8c8c"),
    ("decode_latents", "Decode latents to text", "#6a4ce2"),
]
WIDTH = 7.2      # inches; fills the README column
SIZES = (10, 9, 8)


FINAL_STEP = 3798  # 3 epochs x 1,266 optimizer steps
MODEL_PREFIXES = ["Teacher", "Control", "LatentRAG", "Ablation", "Naive RAG", "Direct"]


def model_and_step(system):
    """('LatentRAG', 2500) from 'LatentRAG, step 2,500'; step None for systems that weren't trained."""
    model = next((m for m in MODEL_PREFIXES if system.startswith(m)), None)
    step = None
    if "step " in system:
        step = int(system.split("step ")[1].split()[0].replace(",", ""))
    elif "final" in system and model in ("Control", "LatentRAG", "Ablation"):
        step = FINAL_STEP
    return model, step


def read_csv(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    return float(s) if s not in ("", None) else None


# ---------------------------------------------------------------------------- tables
def _md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _cell(s, bold=False):
    if s in ("", None):
        return "—"
    return f"**{s}**" if bold else s


def tables():
    """Markdown for every results table in README.md, keyed by name."""
    out = {}
    bold_systems = {"Control (explicit), final", "LatentRAG-0.6B, final"}
    rows = read_csv("full_eval_macro.csv")
    out["full_eval_macro"] = _md_table(
        ["System", "EM", "F1", "Search success", "Teacher overlap", "Retrieval steps", "s / question"],
        [[_cell(r["system"], r["system"] in bold_systems)] +
         [_cell(r[k]) for k in ("em", "f1", "search_success", "teacher_overlap", "retrieval_steps",
                                 "seconds_per_question")] for r in rows])
    rows = read_csv("full_eval_em_by_dataset.csv")
    out["full_eval_em_by_dataset"] = _md_table(
        ["System"] + DATASET_NAMES, [[r["system"]] + [_cell(r[k]) for k in DATASET_COLS] for r in rows])
    rows = read_csv("latency_macro.csv")
    out["latency_macro"] = _md_table(
        ["System", "Read prompt", "Thoughts", "Queries", "Retrieval", "Answer", "Decode latents", "**Total**", "EM"],
        [[r["system"]] + [_cell(r[k]) for k in ("prefill", "thoughts", "queries", "retrieval", "answer",
                                                "decode_latents")]
         + [_cell(r["total"], True), _cell(r["em"])] for r in rows])
    rows = read_csv("latency_total_by_dataset.csv")
    out["latency_total_by_dataset"] = _md_table(
        ["System"] + DATASET_NAMES, [[r["system"]] + [_cell(r[k]) for k in DATASET_COLS] for r in rows])
    rows = read_csv("gate2_macro.csv")
    out["gate2_macro"] = _md_table(
        ["System", "EM", "Cover EM", "F1", "Search success", "Teacher overlap"],
        [[r["system"]] + [_cell(r[k]) for k in ("em", "cover_em", "f1", "search_success", "teacher_overlap")]
         for r in rows])
    rows = read_csv("retriever_recall.csv")
    out["retriever_recall"] = _md_table(
        ["Lists searched (nprobe)", "recall@3, re-ranking 300", "top-1 same as exact", "recall@3, PQ scores only"],
        [[f"{int(r['nprobe']):,}" + (" (server default)" if r["nprobe"] == "2048" else ""),
          _cell(r["recall_at_3_rerank300"], r["nprobe"] == "2048"), r["top1_same_as_exact"],
          r["recall_at_3_pq_only"]] for r in rows])
    rows = read_csv("training_main_run.csv")
    out["training_main_run"] = _md_table(
        ["Held-out metric", "Start", "Step 1,800", "End (3,798)"],
        [[r["metric"], r["start"], r["step_1800"], f"**{r['end_3798']}**"] for r in rows])
    return out


# ---------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base, mid, small = SIZES
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "axes.titlepad": 10,
        "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.edgecolor": "#444444", "axes.labelcolor": "#222222", "text.color": "#222222",
        "xtick.color": "#444444", "ytick.color": "#444444",
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "svg.fonttype": "none",
    })
    return plt


def fig_accuracy_vs_latency(plt):
    macro = {r["system"]: r for r in read_csv("full_eval_macro.csv")}
    lat = {r["system"]: r for r in read_csv("latency_macro.csv")}
    teacher_em = num(macro["Teacher, Search-R1 7B"]["em"])
    points = [  # label, latency row, accuracy row, colour, label offset (points)
        ("Naive RAG", "Naive RAG", "Naive RAG, Qwen3-0.6B", COLORS["Naive RAG"], (8, -4)),
        ("LatentRAG-0.6B", "LatentRAG-0.6B", "LatentRAG-0.6B, final", COLORS["LatentRAG"], (8, -14)),
        ("LatentRAG + decoding\nlatents to text", "LatentRAG + latent decoding", "LatentRAG-0.6B, final",
         COLORS["LatentRAG"], (8, -22)),
        ("Explicit control", "Control (explicit)", "Control (explicit), final", COLORS["Control"], (0, 12)),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ax.axhline(teacher_em, color=COLORS["Teacher"], lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.02, teacher_em + 0.008, f"Search-R1 7B teacher, {teacher_em:.3f}", ha="left", va="bottom",
            color=GREY, fontsize=SIZES[1])
    for label, lrow, arow, color, off in points:
        x, y = num(lat[lrow]["total"]), num(macro[arow]["em"])
        hollow = "decoding" in label
        ax.scatter([x], [y], s=60, color="white" if hollow else color, edgecolor=color, lw=1.6, zorder=3)
        ha = "right" if off[0] < 0 else "center" if off[0] == 0 else "left"
        ax.annotate(f"{label}\n{y:.3f} EM, {x:.2f} s", (x, y), xytext=off, textcoords="offset points",
                    ha=ha, va="bottom" if off[1] > 0 else "top", fontsize=SIZES[1], color="#222222")
    ax.set_xlim(0, 2.1)
    ax.set_ylim(0.10, 0.47)
    ax.set_xlabel("Seconds per question (one at a time, 8 GB GPU)")
    ax.set_ylabel("Exact match (7-dataset average)")
    ax.set_title("LatentRAG keeps 93% of the explicit control's accuracy at 22% of its latency")
    return fig


def fig_latency_breakdown(plt):
    rows = {r["system"]: r for r in read_csv("latency_macro.csv")}
    order = ["Naive RAG", "LatentRAG-0.6B", "LatentRAG + latent decoding", "Control (explicit)"]
    labels = ["Naive RAG", "LatentRAG-0.6B", "LatentRAG + decoding\nlatents to text", "Explicit control"]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    for yi, name in enumerate(order):
        left = 0.0
        for col, _, color in STAGES:
            w = num(rows[name][col])
            if not w:
                continue
            ax.barh(yi, w, left=left, height=0.6, color=color, edgecolor="white", lw=1)
            left += w
        ax.text(num(rows[name]["total"]) + 0.02, yi, f"{num(rows[name]['total']):.2f} s", va="center",
                fontsize=SIZES[1])
    ax.set_yticks(range(len(order)), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 2.0)
    ax.set_xlabel("Seconds per question, by stage (7-dataset average, 100 questions each)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in STAGES]
    ax.legend(handles, [lab for _, lab, _ in STAGES], ncol=3, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), handlelength=1.0, columnspacing=1.2, borderaxespad=0.2)
    c = rows["Control (explicit)"]
    share = (num(c["thoughts"]) + num(c["queries"])) / num(c["total"])
    ax.set_title(f"Writing thoughts and queries as text is {share:.0%} of the control's time",
                 pad=44)
    return fig


def fig_em_by_dataset(plt):
    rows = {r["system"]: r for r in read_csv("full_eval_em_by_dataset.csv")}
    series = [  # row, label, colour, marker, filled
        ("Teacher, Search-R1 7B", "Search-R1 7B teacher", COLORS["Teacher"], "o", False),
        ("Control (explicit), final", "Explicit control", COLORS["Control"], "s", True),
        ("LatentRAG-0.6B, final", "LatentRAG-0.6B", COLORS["LatentRAG"], "o", True),
        ("Naive RAG, Qwen3-0.6B", "Naive RAG", COLORS["Naive RAG"], "D", True),
    ]
    lr, ct = rows["LatentRAG-0.6B, final"], rows["Control (explicit), final"]
    gaps = {d: num(lr[d]) - num(ct[d]) for d in DATASET_COLS}
    worst = min(gaps, key=gaps.get)
    others = max(abs(g) for d, g in gaps.items() if d != worst)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    ys = list(range(len(DATASET_COLS)))[::-1]
    for y in ys:
        ax.axhline(y, color="#eeeeee", lw=0.8, zorder=0)
    for row, label, color, marker, filled in series:
        xs = [num(rows[row][d]) for d in DATASET_COLS]
        ax.scatter(xs, ys, s=42, marker=marker, color=color if filled else "white", edgecolor=color,
                   lw=1.4, zorder=3, label=label)
    ax.set_yticks(ys, DATASET_NAMES)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.66)
    ax.set_ylim(-0.6, len(ys) - 0.4)
    ax.set_xlabel("Exact match (1,000 sampled questions per dataset; Bamboogle 125)")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.3, columnspacing=1.2,
              borderaxespad=0.2)
    name = DATASET_NAMES[DATASET_COLS.index(worst)]
    gap = f"{gaps[worst]:+.3f}".replace("-", "\u2212")
    ax.set_title(f"LatentRAG is within {others:.3f} EM of the control on 6 of 7 datasets ({name}: {gap})",
                 pad=28)
    return fig


def fig_checkpoints(plt):
    rows = read_csv("full_eval_macro.csv")
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
    series = [("Control", "Explicit control", COLORS["Control"], "s"),
              ("LatentRAG", "LatentRAG-0.6B", COLORS["LatentRAG"], "o"),
              ("Ablation", "LatentRAG without\nthe decoding loss", COLORS["Ablation"], "^")]
    for model, label, color, marker in series:
        pts = sorted((step, num(r["em"])) for r in rows
                     for m, step in [model_and_step(r["system"])] if m == model and step)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, lw=1.8, marker=marker, ms=6, zorder=3)
        below_line = model == "Ablation"   # keep its label off the Naive RAG reference line
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 4 if below_line else 0), textcoords="offset points",
                    va="bottom" if below_line else "center", fontsize=SIZES[0], color=color)
    naive = num(next(r["em"] for r in rows if model_and_step(r["system"])[0] == "Naive RAG"))
    ax.axhline(naive, color=COLORS["Naive RAG"], lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(1300, naive + 0.008, f"Naive RAG, {naive:.3f}", color=GREY, fontsize=SIZES[1], va="bottom")
    ax.set_xticks([1300, 2500, 3798], ["1,300\n(~1 epoch)", "2,500\n(~2 epochs)", "3,798\n(3 epochs)"])
    ax.set_xlim(1050, 4700)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel("Optimizer step (16 trajectories each)")
    ax.set_ylabel("Exact match (7-dataset average)")
    ax.set_title("LatentRAG keeps improving through epoch 3; without the decoding loss it lags far behind")
    return fig


def fig_retriever_recall(plt):
    rows = read_csv("retriever_recall.csv")
    x = [int(r["nprobe"]) for r in rows]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.axhline(0.95, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(x[0], 0.95 + 0.01, "pass mark 0.95", color=GREY, fontsize=SIZES[1], va="bottom")
    for col, label, color in [("recall_at_3_rerank300", "IVF-PQ, then exact re-ranking of 300", COLORS["LatentRAG"]),
                              ("recall_at_3_pq_only", "IVF-PQ scores only", COLORS["Teacher"])]:
        y = [num(r[col]) for r in rows]
        ax.plot(x, y, color=color, lw=1.8, marker="o", ms=5)
        ax.annotate(label, (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=SIZES[1], color=color)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.minorticks_off()
    ax.set_xlim(200, 2048 * 4.2)
    ax.set_ylim(0.5, 1.03)
    ax.set_xlabel("IVF lists searched per query (of 16,384)")
    ax.set_ylabel("Recall@3 vs exact search")
    ax.set_title("Exact re-ranking is what makes the CPU index accurate (1,000 eval questions)")
    return fig


FIGURES = {
    "accuracy_vs_latency": fig_accuracy_vs_latency,
    "latency_breakdown": fig_latency_breakdown,
    "em_by_dataset": fig_em_by_dataset,
    "checkpoints": fig_checkpoints,
    "retriever_recall": fig_retriever_recall,
}


def draw(names=None, out_dir=ASSETS):
    """Draw the named figures (default all) into out_dir; returns {name: (fig, path)}."""
    plt = _style()
    os.makedirs(out_dir, exist_ok=True)
    made = {}
    for name in names or FIGURES:
        fig = FIGURES[name](plt)
        path = os.path.join(out_dir, f"{name}.png")
        fig.savefig(path)
        made[name] = (fig, path)
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tables", action="store_true", help="print the README tables instead of drawing")
    p.add_argument("--out", default=ASSETS)
    args = p.parse_args(argv)
    if args.tables:
        for name, md in tables().items():
            print(f"<!-- table: {name} -->\n{md}\n")
        return
    for _fig, path in draw(out_dir=args.out).values():
        print(f"wrote {os.path.relpath(path, REPO_ROOT)}")


if __name__ == "__main__":
    main()
