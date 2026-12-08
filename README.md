# LatentRAG on Qwen3-0.6B, trained on one 8 GB GPU

We reimplemented [LatentRAG](https://arxiv.org/abs/2605.06285) (Zheng and Worring, NeurIPS 2026) at a much smaller scale. The authors trained Qwen2.5-7B on two 94 GB GPUs. We trained Qwen3-0.6B-Base on one 8 GB consumer card, and compared it with a control model that has the same base, data and training schedule but writes its reasoning and search queries out as text.

This is a fork of the [authors' code](https://github.com/zhengyijia/LatentRAG); their README is in [docs/upstream-README.md](docs/upstream-README.md). It is a class project for NLP (CS 52570) at Purdue University Northwest, by Justin Meng and Jih Bin Luo Liu.

## How LatentRAG works

RAG (retrieval-augmented generation) means a language model looks passages up in a corpus, here 21 million Wikipedia passages, before it answers. A search agent such as Search-R1 does this in rounds. Each round it writes out its reasoning, writes a search query, reads the passages that come back, and repeats until it can answer. Generating all that text one token at a time is where most of its time goes.

LatentRAG doesn't write that text. Each round, the model reads 4 special "thought" tokens in one forward pass and uses them to choose between searching and answering. To search, it reads 16 "query" tokens in a second pass. A small trained adapter feeds the model's hidden states at those 16 positions into an embedding model (Qwen3-Embedding-0.6B), which outputs one search vector, and the retriever looks that vector up directly. Only the final answer is generated as text.

It learns by imitating a teacher, Search-R1 7B, from the teacher's recorded runs ("trajectories": thoughts, queries, retrieved passages, answer). Three losses train it:

- an answer loss;
- an alignment loss, so that each search vector ranks candidate passages the way the teacher's text query does;
- a decoding loss, so that the thought and query tokens can be decoded back into the teacher's text.

Both models are fine-tuned with LoRA, a small set of added weights, rather than by changing all of their weights.

```mermaid
flowchart LR
    Q["Question"] --> LLM["Qwen3-0.6B-Base + LoRA<br/>4 thought tokens: search or answer?<br/>16 query tokens"]
    LLM -- "hidden states at the query tokens" --> ADP["Adapter"]
    ADP --> EMB["Qwen3-Embedding-0.6B + LoRA"]
    EMB -- "one search vector, no text" --> SRV["Retrieval server<br/>(CPU index, exact re-ranking)"]
    SRV -- "top 3 passages" --> LLM
    LLM -- "after up to 4 rounds" --> A["Answer (text)"]
```

## Results

![Exact match against seconds per question for Naive RAG, LatentRAG and the control](assets/port/accuracy_vs_latency.png)

Accuracy is averaged over 7 QA benchmarks (NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle), on 1,000 sampled questions per dataset (Bamboogle has only 125), 6,125 questions in all. Every system we ran answered the same questions through the same retrieval server. The teacher's scores come from the authors' runs on those questions, which used exact search on a GPU. Times come from the latency benchmark further down (100 questions per dataset, one at a time).

- **LatentRAG reaches 93% of the control's exact match** (0.349 vs 0.374) **in 22% of the time** (0.40 vs 1.79 s per question, 4.5× faster).
- **Its thought and query steps take 0.18 s, against 1.56 s for the control.** Writing thoughts and queries as text is 87% of the control's time.
- **The decoding loss matters at 0.6B.** Without it, exact match at step 2,500 is 0.177 instead of 0.321.
- Both models beat Naive RAG, which retrieves once and then answers (0.156), and Direct, which answers without retrieval (0.032).

### What we compared

| System | What it is |
|---|---|
| **LatentRAG** | Qwen3-0.6B-Base with LoRA, trained for 3 epochs on 20k teacher trajectories, as described above. |
| **Control** | The same base model, data and 3 epochs, trained with the authors' `SFTModel` code. It writes thoughts and queries as text, like the teacher. This is the main comparison. |
| Ablation | LatentRAG trained without the decoding loss (`custom_training.decode_thought=false custom_training.decode_subquery=false`), stopped at step 2,500. |
| Teacher (Search-R1 7B) | The model whose trajectories we trained on. |
| Naive RAG | Qwen3-0.6B (the chat model, thinking off). Retrieves the top 3 passages for the question once, then answers. |
| Direct | Qwen3-0.6B (the chat model, thinking off), no retrieval. |

**Metrics.** These come from the authors' scoring code. Answers are compared after lower-casing and removing punctuation and articles.

- *EM* (exact match): the answer equals a gold answer.
- *F1*: word overlap with the best-matching gold answer.
- *Search success*: some passage retrieved in any round contains a gold answer. Systems that search several times retrieve more passages than Naive RAG's 3, so they score higher almost by default. The match is a plain substring test, so a short answer like "no" also matches inside "know".
- *Teacher overlap*: the share of the teacher's retrieved passages that the system also retrieved.
- *Search rounds*: the average number of searches per question.
- *s / question*: wall-clock time per question in this run. LatentRAG and the control ran one question at a time. The baselines ran in batches of 8 and 32, so their times are left out here (see the latency benchmark instead).

<!-- table: full_eval_macro -->
| System | EM | F1 | Search success | Teacher overlap | Search rounds | s / question |
|---|---|---|---|---|---|---|
| Teacher (Search-R1 7B) | 0.434 | 0.515 | 0.611 | — | 2.42 | — |
| **Control, final** | 0.374 | 0.450 | 0.580 | 0.749 | 2.34 | 1.81 |
| **LatentRAG, final** | 0.349 | 0.416 | 0.546 | 0.478 | 2.54 | 0.40 |
| LatentRAG, step 2,500 | 0.321 | 0.389 | 0.523 | 0.427 | 2.31 | 0.36 |
| LatentRAG, step 1,300 | 0.243 | 0.300 | 0.389 | 0.252 | 3.10 | 0.46 |
| Ablation, step 2,500 | 0.177 | 0.221 | 0.262 | 0.113 | 2.89 | 0.43 |
| Ablation, step 1,300 | 0.086 | 0.126 | 0.058 | 0.000 | 3.95 | 0.54 |
| Control, step 2,500 | 0.364 | 0.441 | 0.573 | 0.744 | 2.27 | 1.80 |
| Control, step 1,300 | 0.363 | 0.439 | 0.576 | 0.748 | 2.40 | 1.92 |
| Naive RAG | 0.156 | 0.216 | 0.443 | — | 1.00 | — |
| Direct | 0.032 | 0.096 | — | — | 0 | — |

"Final" is step 3,798, the end of epoch 3. Steps 1,300 and 2,500 are close to the ends of epochs 1 and 2.

![Exact match per dataset for the teacher, the control, LatentRAG and Naive RAG](assets/port/em_by_dataset.png)

LatentRAG is level with the control on HotpotQA and a little behind on the other datasets. The largest gap is on Bamboogle, the smallest set: with 125 questions, each one moves its EM by 0.008.

<details>
<summary>Exact match per dataset, every system</summary>

<!-- table: full_eval_em_by_dataset -->
| System | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| Teacher (Search-R1 7B) | 0.446 | 0.624 | 0.496 | 0.430 | 0.456 | 0.203 | 0.384 |
| Control, final | 0.392 | 0.523 | 0.460 | 0.363 | 0.417 | 0.156 | 0.304 |
| LatentRAG, final | 0.376 | 0.512 | 0.440 | 0.377 | 0.385 | 0.129 | 0.224 |
| LatentRAG, step 2,500 | 0.344 | 0.474 | 0.438 | 0.350 | 0.331 | 0.094 | 0.216 |
| LatentRAG, step 1,300 | 0.273 | 0.325 | 0.346 | 0.264 | 0.284 | 0.050 | 0.160 |
| Ablation, step 2,500 | 0.187 | 0.279 | 0.195 | 0.175 | 0.249 | 0.028 | 0.128 |
| Ablation, step 1,300 | 0.055 | 0.068 | 0.079 | 0.105 | 0.259 | 0.006 | 0.032 |
| Control, step 2,500 | 0.389 | 0.518 | 0.458 | 0.343 | 0.396 | 0.147 | 0.296 |
| Control, step 1,300 | 0.382 | 0.515 | 0.463 | 0.353 | 0.387 | 0.150 | 0.288 |
| Naive RAG | 0.179 | 0.333 | 0.354 | 0.099 | 0.059 | 0.022 | 0.048 |
| Direct | 0.009 | 0.016 | 0.013 | 0.061 | 0.124 | 0.000 | 0.000 |

</details>

### Where the time goes

`src/evaluate_with_step_wise_time.py` times each stage, one question at a time, with nothing else on the GPU: 100 sampled questions per dataset, 700 in all. EM in this table is on that smaller sample, so it is noisier than in the main table.

![Seconds per question split into stages for each system](assets/port/latency_breakdown.png)

<!-- table: latency_macro -->
| System | Read input | Thoughts | Queries | Retrieval | Answer | Decode to text | **Total** | EM |
|---|---|---|---|---|---|---|---|---|
| LatentRAG | 0.056 | 0.114 | 0.065 | 0.097 | 0.058 | — | **0.397** | 0.373 |
| LatentRAG + decoding to text | 0.056 | 0.115 | 0.066 | 0.091 | 0.058 | 0.553 | **0.947** | 0.373 |
| Control | 0.053 | 1.261 | 0.298 | 0.116 | 0.053 | — | **1.787** | 0.409 |
| Naive RAG | 0.079 | — | — | 0.045 | 0.068 | — | **0.195** | 0.163 |

All times are seconds per question. The total is wall-clock time, so it is a few milliseconds more than the sum of the stages.

- "Decode to text" turns LatentRAG's thought and query tokens back into readable text, so a person can inspect them. Answering doesn't need it.
- Retrieval costs every system about the same, 0.05 to 0.12 s, so running the index on the CPU doesn't favor one system. It is about a quarter of LatentRAG's time. LatentRAG's retrieval is a little faster than the control's because it sends a vector, so the server doesn't have to encode a text query.

<details>
<summary>Total seconds per question, per dataset</summary>

<!-- table: latency_total_by_dataset -->
| System | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| LatentRAG | 0.309 | 0.331 | 0.313 | 0.425 | 0.476 | 0.495 | 0.427 |
| LatentRAG + decoding to text | 0.732 | 0.968 | 0.703 | 1.009 | 1.060 | 1.184 | 0.971 |
| Control | 1.347 | 1.606 | 1.191 | 2.023 | 2.251 | 2.424 | 1.664 |
| Naive RAG | 0.212 | 0.186 | 0.179 | 0.228 | 0.193 | 0.188 | 0.177 |

</details>

### How the models learned

![Exact match at steps 1,300, 2,500 and 3,798 for the control, LatentRAG and the ablation](assets/port/checkpoints.png)

The control reaches 0.363 after one epoch and gains only 0.011 more. LatentRAG climbs from 0.243 to 0.321 to 0.349, so its third epoch still helps, even though its answer loss on validation examples stopped improving around step 1,400. Without the decoding loss, retrieval barely works at step 1,300 (search success 0.058, teacher overlap 0.000), and the model keeps searching until it hits the 4-round limit.

The control's text queries retrieve 75% of the teacher's passages, and LatentRAG's search vectors retrieve 48%. Yet its accuracy is close to the control's, so the other passages it finds seem nearly as useful.

### Compared with the paper

The paper's Table 1 uses the same embedding model and corpus, exact search and the full test sets. Its average EM, on the same 0–1 scale as ours: Direct 0.178, Naive RAG 0.257, Search-R1 teacher 0.425, LatentRAG (Qwen2.5-7B) 0.435. Average time per question was 593 ms for LatentRAG and 5,372 ms for the teacher.

- At 7B, LatentRAG slightly beats its teacher. At 0.6B it keeps 80% of the teacher's EM (0.349 vs 0.434 on our sample, where the teacher scores close to its full-test 0.425).
- In the paper, Naive RAG gets 59% of LatentRAG's EM; here it gets 45%. Searching several times matters more for a small model.
- The paper has no text-writing model of the student's size, so the comparison with the control is ours.

### Limits of these results

- Each system was trained once, with one seed, and tested on 1,000 questions per dataset (125 for Bamboogle). We report no confidence intervals. The standard error of a 7-dataset average is about 0.007, so differences of about 0.01 EM are within noise.
- The retriever's recall (0.983 against exact search, below) was measured with questions encoded as text, which is what the control and Naive RAG send. LatentRAG's search vectors weren't checked; [docs/port-notes.md](docs/port-notes.md#open-issues) says how to do it.
- Times are from one 8 GB consumer GPU with the retriever on the CPU. On other hardware the absolute times will differ; compare the ratios between systems.
- The control and LatentRAG each hold out 256 trajectories for validation during training. Each picks them from its own length-filtered list, so the two validation sets may differ by a trajectory. Test scores are not affected.

## What we changed to run on one 8 GB GPU

The full details and measurements are in [docs/port-notes.md](docs/port-notes.md).

1. **A third model didn't fit in memory.** Training keeps the LLM, the trainable embedding model, and a frozen copy of the embedding model that only produces target vectors for the alignment loss. With all three on the card, the first training step ran out of memory. Those target vectors never change, so `tools/build_reference_cache.py` computes them once (about 1 GB on disk), and training reads them from disk. With the cache, a short run peaked at 6,777 MiB of the card's 8,151 MiB, and a test on the longest trajectories at about 7.5 GB.
2. **The search index didn't fit.** The authors' retriever keeps all 21M passage vectors (43 GB) in GPU or CPU memory. We serve the same REST API from a 3 GB compressed approximate-search index on the CPU (FAISS IVF-PQ). It finds 300 candidates per query, which are then re-scored exactly against the original vectors, read from disk. Recall@3, the share of exact search's top 3 passages that this server also returns, is 0.983. A query takes about 45 ms.
3. **Newer libraries.** Our card (RTX 50-series) needs a PyTorch build for CUDA 12.8; we used PyTorch 2.10 with transformers 5.20.2. We used PyTorch's built-in attention (SDPA) instead of flash-attention, and dropped DeepSpeed, whose import needs a full CUDA toolkit. That took a few small code fixes, listed in the port notes.

![Recall@3 against the number of index lists searched, with and without exact re-ranking](assets/port/retriever_recall.png)

We also fixed a bug in the authors' timing code: in the step-wise Naive RAG path, the first token of every answer was dropped ("Brown." for "James Brown."), which gave it 0.011 EM. Fixed, it gives exactly the same EM as the accuracy path (0.163 on the same questions).

## Reproduce

### Requirements

- Linux x86_64 with an NVIDIA GPU and a driver for CUDA 12.8. We used one 8 GB card and 32 GB RAM. The pinned packages (vLLM, Triton, the CUDA wheels) don't install on macOS or Windows.
- Disk: about 70 GB for the data. Evaluation alone needs about 69 GB, or 62 GB without the teacher's scores and teacher overlap (step 3 below). Each training run needs up to 85 GB more, because the config saves a 2.2 GB checkpoint every 100 steps; delete the ones you don't need after the run.
- Training needs the GPU to itself. The retrieval server needs about 5 GB RAM, plus 1.3 GB of GPU when it encodes text queries.

### Install

You need [uv](https://docs.astral.sh/uv/), a fast installer for Python packages.

```bash
git clone https://github.com/JM3927/LatentRag-Reimplementation-0.6B.git
cd LatentRag-Reimplementation-0.6B
git checkout refactor-qa                             # this version, until it is merged
uv venv -p 3.10 .venv
source .venv/bin/activate
uv pip install --no-deps -r requirements-qwen3.txt
source env.sh                                        # in every new shell (env.fish for fish)
```

`env.sh` activates the environment, puts `src/` on the Python path, and keeps wandb (the training logger) offline. The `main` branch holds the authors' original code.

`--no-deps` installs exactly the listed versions, without checking each package's own requirements. A normal install fails, because vLLM 0.17.1 asks for transformers below version 5, and the port runs on 5.20.2. We tested this install in a fresh environment on a Linux machine without a GPU: the training, evaluation and retrieval code imports, and the tests pass. We haven't run training or evaluation on a freshly set-up GPU machine.

### Data

`data/` is not in git, and it can be a symlink to a bigger disk. Run these commands from the repo root. The models (Qwen3-0.6B-Base, Qwen3-0.6B and Qwen3-Embedding-0.6B, about 1.2 GB each) download on first use. The two `LatentRAG/...` repos on Hugging Face are private: ask to join the `LatentRAG` organization, then run `hf auth login`.

| Path under `data/` | Size | How to get it | Needed for |
|---|---|---|---|
| `corpus/wiki18_100w.jsonl` | 14 GB | `bash scripts/preprocessing/download_corpus.sh` (needs `unzip`) | everything |
| `corpus/wiki18_100w_qwen3-embedding-0.6b_fp16_shard/` | 43 GB | `hf download zhengyijia142/wiki18_100w_qwen3-embedding-0.6b_fp16_shard --repo-type dataset --local-dir data/corpus/wiki18_100w_qwen3-embedding-0.6b_fp16_shard` | retrieval server, index build, reference cache |
| `qa_data/` | 0.7 GB | `bash scripts/preprocessing/download_qa_data.sh` | evaluation |
| `reasoning_steps/` | 6.3 GB | `hf download zhengyijia142/SearchR1_AutoRefine_reasoning_steps_qwen3-embedding-0.6b --repo-type dataset --local-dir data/reasoning_steps` | training; the teacher's scores and teacher overlap |
| `reasoning_steps_subset20k/` | 0.5 GB | `python tools/make_subsets.py --no-full` | training |
| `reference_cache/subset20k_qwen3-embedding-0.6b/` | 1.1 GB | `python tools/build_reference_cache.py` (GPU, about 2.5 min) | training |
| `corpus/ivfpq/` | 2.9 GB | `hf download LatentRAG/wiki18_100w_qwen3-embedding-0.6b_ivfpq --repo-type dataset --local-dir data/corpus/ivfpq`, or build it with `python tools/build_ivfpq.py` (CPU, 1–3 h) | retrieval server |
| `corpus/wiki18_100w.offsets.npy` | 0.2 GB | made automatically the first time the server starts | retrieval server |
| `runs/main/` | 1.6 GB | `hf download LatentRAG/LatentRAG-Qwen3-0.6B --local-dir data/runs/main`, or train your own | evaluation |

The server refuses an index folder without the `NORMALIZED` marker file that `tools/build_ivfpq.py` writes, so check that the downloaded `corpus/ivfpq/` has it. The shared model has the final weights (step 3,798) and `checkpoint-1300/`. It has no optimizer state, so it can't be used to resume training. The step-2,500 checkpoint, the control and the ablation aren't shared; to reproduce those rows, train them.

### Evaluate

```bash
# 1. the retrieval server; leave it running (about 10 s to start, serves on 127.0.0.1:8001)
bash scripts/launch_retriever_server/launch_qwen3-embedding-0.6b_ivfpq.sh

# 2. in a second shell
bash scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh data/runs/main ++data.sampling=1000
bash scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh data/runs/main/checkpoint-1300 ++data.sampling=1000
bash scripts/evaluation/eval_sftmodel_qwen3-0.6b-base.sh data/runs/control ++data.sampling=1000   # if you trained it
bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh naive_rag ++data.sampling=1000
bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh direct ++data.sampling=1000

# 3. the teacher's scores on the same questions, and teacher overlap
python tools/teacher_row.py --sampling 1000
python tools/score_teacher_overlap.py data/runs/main/evaluation_output --sampling 1000
```

- Results go to `<run folder>/evaluation_output/` (baselines: `data/runs/baselines/<config>/evaluation_output/`), one JSON file per dataset. A file that already exists is skipped, so an interrupted evaluation can be restarted with the same command.
- LatentRAG only sends vectors. If it is the only thing you evaluate, start the server with `bash scripts/launch_retriever_server/launch_qwen3-embedding-0.6b_ivfpq.sh ivfpq.load_encoder=false` to save 1.3 GB of GPU.
- For the latency benchmark, put `LATENCY=1` in front of an eval command and use `++data.sampling=100`. Among the baselines it works for Naive RAG only. For LatentRAG's "decoding to text" row, also set `BATCH_LATENT_DECODING=true`.

### Train

```bash
python tools/make_subsets.py --no-full        # the ~20k-trajectory subset (CPU)
python tools/build_reference_cache.py         # target vectors (GPU, ~2.5 min)
RUN_DIR=data/runs/main bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh      # ~17 h
RUN_DIR=data/runs/control bash scripts/training/train_sftmodel_qwen3-0.6b-base_qwen3-embedding-0.6b.sh    # ~6 h
RUN_DIR=data/runs/ablation-nodecode bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh \
    custom_training.decode_thought=false custom_training.decode_subquery=false                           # stop it by hand after checkpoint-2500
```

- `tools/build_reference_cache.py` checks its output against a fresh encoding of 2,000 passages, and stops with an error if they don't match.
- A relative `RUN_DIR` is relative to the repo root. To resume a run, stop it with Ctrl-C and rerun the same command with the same `RUN_DIR`. It continues from the newest complete checkpoint, with the same batch order. It refuses a folder whose checkpoints were trained with different settings (so the ablation can't continue the main run by mistake), and a folder whose run has finished.
- To change a setting, add `key=value` at the end of the command. Use `++key=value` for a key that isn't in the config file, or that the script already sets (`data.data_path`, `data.train_files`, `retriever.corpus_path`).
- To train on another set of trajectories, set `DATA_PATH` and point the reference cache at one built from it, e.g. for every correct trajectory (`make_subsets.py` without `--no-full`):
  ```bash
  python tools/build_reference_cache.py --src data/reasoning_steps_correct --out data/reference_cache/correct_qwen3-embedding-0.6b
  DATA_PATH=$PWD/data/reasoning_steps_correct RUN_DIR=data/runs/full bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh \
      retriever.reference_cache_path=data/reference_cache/correct_qwen3-embedding-0.6b
  ```
- The ablation keeps the main run's 3-epoch learning-rate schedule and is stopped at step 2,500. Don't train it for 2 epochs or set `max_steps`: the learning rate would then decay on a different schedule, and the comparison with the main run's checkpoints would mix that in.
- `python tools/smoke_test_gpu.py` is a quick check that your card, driver and libraries work: it runs the language model's forward and backward pass with LoRA and gradient checkpointing on one 3,000-token sequence and prints the peak memory. It isn't an exact memory budget for a training step (its docstring explains why).

### Rebuild the tables and figures

The numbers in this README live in `results/*.csv`.

- `tools/summarize_eval.py` updates `results/full_eval_*.csv` from `evaluation_output/` folders, and `results/latency_*.csv` from `evaluation_with_step_wise_time_output/` folders with `--latency`. It replaces the rows for the systems you give it and keeps every other row, so you can rebuild one system at a time. `--teacher-row` adds the teacher's row. The labels must be exactly the ones the tables use; the tool's `--help` lists them.
- The Gate 2, retriever recall and training-curve CSVs were typed in from the runs' logs. So were the baselines' blank cells (their times came from batched runs).
- `tools/make_figures.py` draws `assets/port/*.png` and prints this README's tables.

```bash
python tools/summarize_eval.py --sampling 1000 --teacher-overlap --teacher-row --out results/full_eval \
    "Control, final=data/runs/control/evaluation_output" \
    "LatentRAG, final=data/runs/main/evaluation_output"          # one LABEL=folder per system
python tools/summarize_eval.py --latency --sampling 100 --out results/latency \
    --decoding-label "LatentRAG + decoding to text" \
    "LatentRAG=data/runs/main/evaluation_with_step_wise_time_output" \
    "LatentRAG + decoding to text=data/runs/main/evaluation_with_step_wise_time_output"   # ...and Control, Naive RAG
python tools/make_figures.py           # figures
python tools/make_figures.py --tables  # Markdown tables to paste into this README
```

LatentRAG's latency runs with and without `BATCH_LATENT_DECODING=true` write to the same folder; `--decoding-label` says which label reads which files.

### Tests

```bash
uv pip install -r requirements-dev.txt
pytest          # under a minute on a CPU; no GPU, data or downloads needed
ruff check .
```

The tests run the retrieval server, index builder, reference cache, data tools, resume logic, configs, shell scripts and metric definitions on small made-up data. They also check that every table in this README matches `results/`. They don't train or evaluate a model; the GPU runs above are what test that.

## Repository layout

| Path | What's there |
|---|---|
| `src/` | The authors' training, evaluation, model and retriever code, plus ours: the CPU retrieval server (`retriever/ivfpq_retriever.py`, `launch_retriever_server_ivfpq.py`), `reference_cache.py`, `resume.py`, `eval_files.py` and `retriever/shards.py` |
| `tools/` | Our command-line tools: training subset, reference cache, index build, recall check, teacher scores and overlap, result tables, figures, GPU smoke test |
| `config/` | Configuration files (Hydra). Ours are the `*qwen3-0.6b*` files, `retriever_server_ivfpq.yaml` and `gpu_env/*/gpu_1_8g.yaml` |
| `scripts/` | Shell scripts to run things. Ours have `qwen3-0.6b` or `ivfpq` in the name |
| `results/` | Every reported number, as CSV |
| `assets/port/` | The figures in this README |
| `tests/` | CPU tests |
| `docs/port-notes.md` | Full notes: every change from the authors' code, the memory and retrieval-server measurements, the training runs, the project log, open issues |
| `docs/review-log.md` | How this version was reviewed: every finding, whether an independent check confirmed it, and the fix |

## Credits

The method, the training data, the precomputed passage vectors and most of the code are from the LatentRAG authors. If you use this work, cite their paper:

```
@inproceedings{zheng2026latentrag,
  title={LatentRAG: Latent Reasoning and Retrieval for Efficient Agentic RAG},
  author={Yijia Zheng and Marcel Worring},
  booktitle={NeurIPS},
  year={2026}
}
```

The QA datasets come from [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG). The authors generated the teacher trajectories with [Search-R1](https://github.com/PeterGriffinJin/Search-R1). MIT License, as for the original ([LICENSE](LICENSE)).
