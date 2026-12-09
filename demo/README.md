# Race replay demo

`replay.html` replays recorded runs from the latency benchmark (100 questions per dataset, one at a time):
LatentRAG, the explicit control and Naive RAG answer the same question on one clock, at their measured stage
times. Ten questions are included, with examples where each system wins.

**To open it**, double-click `replay.html` (Windows, macOS or Linux) or drag it into Edge, Chrome, Firefox or
Safari. It is a single self-contained file: no server, no internet connection and no GPU needed, so it can be
copied to any laptop on its own.

- Pick a question, choose a speed (real time, 4× or 10× slower) and press **Play**, or press Space.
- Left and right arrow keys move between questions.
- "Show the slots read back as text" shows what LatentRAG's thought and query slots decode to.

**To rebuild it** (needs the evaluation outputs under `data/runs/`):

```
python demo/build_replay.py
```

It reads the step-wise timing outputs of `data/runs/main`, `data/runs/control` and
`data/runs/baselines/few_shot_rag_qwen3-0.6b`, plus `results/*.csv` for the summary figures, and writes
`replay.html` from `replay_template.html`.
