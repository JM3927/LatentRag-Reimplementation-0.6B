"""Build demo/replay.html: a self-contained page that replays recorded latency-benchmark runs.

Reads the step-wise latency outputs (100 questions per dataset, one at a time) of LatentRAG
(plain and with decoding to text), the explicit control and Naive RAG, picks the questions in
EXAMPLES, and writes their per-step timings, texts and retrieved passages into the page.

    python demo/build_replay.py            # from the repo root; writes demo/replay.html
"""
import csv
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = "evaluation_with_step_wise_time_output"
RUNS = {
    "latent": ("data/runs/main", "EVAL_sampled_100_bs1_"),
    "decoded": ("data/runs/main", "EVAL_sampled_100_batch_subquery_decoding_bs1_"),
    "control": ("data/runs/control", "EVAL_sampled_100_bs1_"),
    "naive": ("data/runs/baselines/few_shot_rag_qwen3-0.6b", "EVAL_sampled_100_bs1_"),
}
LABELS = {"nq": "NQ", "triviaqa": "TriviaQA", "popqa": "PopQA", "hotpotqa": "HotpotQA",
          "2wikimultihopqa": "2Wiki", "musique": "MuSiQue", "bamboogle": "Bamboogle"}
# (dataset, start of the question text, outcome group[, note shown under the replay])
EXAMPLES = [
    ("bamboogle", "When did the president who said Tear Down This Wall die", "both"),
    ("hotpotqa", "In what year was the narrator of \"Blackadder's Christmas Carol\" born", "both"),
    ("bamboogle", "What's the capital of the state that the Space Needle is at", "both"),
    ("2wikimultihopqa", "Who is the spouse of the director of film Marianne And Juliane", "both"),
    ("nq", "who plays the queen in victoria and abdul", "both"),
    ("nq", "who expanded the palace of versailles to its present size", "both"),
    ("bamboogle", "When was the person who said", "latent",
     "The explicit control searched the quotation's literal words and landed on Discworld's Death. LatentRAG's search vector found J. Robert Oppenheimer. Its thought slots, read back as text, later say 1910, yet it answers 1904 correctly: the read-back text only approximates what the slots hold."),
    ("musique", "Who is the sibling of the player who won the 2012 U.S. Open", "latent",
     "The explicit control's text query retrieved the 2012 U.S. Open in golf and followed Webb Simpson. LatentRAG's first search vector found the tennis final."),
    ("bamboogle", "Who was president of the United States in the year that Citibank was founded", "control",
     "Both find that Citibank was founded in 1812. LatentRAG's second query slots read back as the same words as the explicit control's query, but their search vector retrieved pages about Woodrow Wilson and Grover Cleveland, so it never sees the answer."),
    ("bamboogle", "What's the capital city of the country that was the champion of the 2010 World Cup", "control",
     "The same first query sent LatentRAG to cricket's 2010 World Twenty20 and the explicit control to the FIFA final. From there LatentRAG's reasoning drifts from England to Australia."),
]


def load(run, ds):
    d, pre = RUNS[run]
    f = glob.glob(os.path.join(ROOT, d, OUT, f"{pre}{ds}_*.jsonl"))
    assert len(f) == 1, (run, ds, f)
    with open(f[0], encoding="utf-8") as fh:
        return json.load(fh)["results"]


def passages(step):
    out = []
    for c in step[:3]:
        title, _, body = c["text"].replace('""', '"').partition("\n")
        out.append({"title": title.strip().strip('"'), "text": re.sub(r"\s+", " ", body).strip()[:220],
                    "score": round(c["score"], 3)})
    return out


def timeline(item, texts=None, latent=False):
    """Steps in the order they ran, each with its measured seconds."""
    t = item["extra_info"]["step_wise_time"]
    get = lambda k, i: (t.get(k) or [None] * 99)[i] if i < len(t.get(k) or []) else None
    steps, n_turns = [], len(item["infer_time_each_steps"])
    for i in range(n_turns):
        steps.append({"kind": "prompt", "t": get("prefill_time", i) or 0})
        th = get("thought_generation_time", i)
        if th is not None:
            steps.append({"kind": "thought", "t": th, "text": (texts or {}).get("thoughts", [None] * 9)[i] if texts else None})
        if get("subquery_generation_time", i) is not None:
            q = (texts or {}).get("subqueries", [None] * 9)[i] if texts else None
            steps.append({"kind": "query", "t": get("subquery_generation_time", i), "text": q})
            steps.append({"kind": "search", "t": get("retrieval_time", i) or 0, "passages": passages(item["chunk_items"][i])})
        elif get("answer_generation_time", i) is not None:
            steps.append({"kind": "answer", "t": get("answer_generation_time", i), "text": item["answer"]})
    return steps


def system(item, texts=None, latent=False):
    steps = timeline(item, texts, latent)
    return {"answer": item["answer"], "correct": bool(item["em_score"]),
            "total": round(sum(s["t"] for s in steps), 4), "searches": len(item["chunk_items"]), "steps": steps}


def naive(item):
    t = item["extra_info"]["step_wise_time"]
    steps = [{"kind": "search", "t": t["retrieval_time"][0], "passages": passages(item["chunk_items"][0])},
             {"kind": "prompt", "t": t["prefill_time"][0]},
             {"kind": "answer", "t": t["answer_generation_time"][0], "text": item["answer"]}]
    return {"answer": item["answer"], "correct": bool(item["em_score"]),
            "total": round(sum(s["t"] for s in steps), 4), "searches": 1, "steps": steps}


def summary():
    with open(os.path.join(ROOT, "results/full_eval_macro.csv"), encoding="utf-8", newline="") as f:
        acc = {r["system"]: r for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, "results/latency_macro.csv"), encoding="utf-8", newline="") as f:
        lat = {r["system"]: r for r in csv.DictReader(f)}
    return {"em_latent": float(acc["LatentRAG, final"]["em"]), "em_control": float(acc["Control, final"]["em"]),
            "em_naive": float(acc["Naive RAG"]["em"]), "em_teacher": float(acc["Teacher (Search-R1 7B)"]["em"]),
            "s_latent": float(lat["LatentRAG"]["total"]), "s_control": float(lat["Control"]["total"]),
            "s_naive": float(lat["Naive RAG"]["total"]),
            "tq_latent": float(lat["LatentRAG"]["thoughts"]) + float(lat["LatentRAG"]["queries"]),
            "tq_control": float(lat["Control"]["thoughts"]) + float(lat["Control"]["queries"])}


def main():
    cache, examples = {}, []
    for ds, prefix, group, *note in EXAMPLES:
        if ds not in cache:
            cache[ds] = {r: load(r, ds) for r in RUNS}
        runs = cache[ds]
        idx = [i for i, it in enumerate(runs["latent"]) if it["query"].startswith(prefix)]
        assert len(idx) == 1, (ds, prefix, idx)
        i = idx[0]
        lat, dec, ctl, nai = (runs[r][i] for r in ("latent", "decoded", "control", "naive"))
        assert lat["query_id"] == dec["query_id"] == ctl["query_id"] == nai["query_id"]
        # decoded texts belong to the same steps only if the decoding run took the same path
        same = lat["answer"] == dec["answer"] and [s and [c["chunk_id"] for c in s] for s in lat["chunk_items"]] == \
            [s and [c["chunk_id"] for c in s] for s in dec["chunk_items"]]
        texts = {"thoughts": dec.get("thoughts") or [], "subqueries": dec.get("subqueries") or []} if same else None
        examples.append({
            "id": f"{ds}-{i}", "dataset": LABELS[ds], "group": group, "question": lat["query"],
            "note": note[0] if note else "",
            "gold": lat["golden_answers"],
            "latent": system(lat, texts, latent=True),
            "decode_s": round(sum(dec["extra_info"]["step_wise_time"].get("batch_decoding_time") or [0]), 4),
            "control": system(ctl, {"thoughts": ctl.get("thoughts") or [], "subqueries": ctl.get("subqueries") or []}),
            "naive": naive(nai),
        })
        assert same, f"decoding run diverged for {ds}-{i}"
    data = {"summary": summary(), "examples": examples}
    with open(os.path.join(HERE, "replay_template.html"), encoding="utf-8") as f:
        page = f.read()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*REPLAY_DATA*/null", blob)
    with open(os.path.join(HERE, "replay.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"wrote demo/replay.html: {len(examples)} questions, {len(blob):,} bytes of data")
    for e in examples:
        print(f"  {e['id']:20} L {e['latent']['total']:.2f}s {'ok' if e['latent']['correct'] else 'x '} | "
              f"C {e['control']['total']:.2f}s {'ok' if e['control']['correct'] else 'x '} | {e['question'][:60]}")


if __name__ == "__main__":
    main()
