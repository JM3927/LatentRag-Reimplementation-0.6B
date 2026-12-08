# LatentRAG on Qwen3-0.6B, trained on one 8 GB GPU

We reimplemented [LatentRAG](https://arxiv.org/abs/2605.06285) (Zheng and Worring, NeurIPS 2026) at a much smaller scale. The authors trained Qwen2.5-7B on two 94 GB GPUs. We trained Qwen3-0.6B-Base on a single 8 GB consumer card, then compared it with an otherwise identical model that writes its reasoning and search queries out as text.

This is a fork of the [authors' code](https://github.com/zhengyijia/LatentRAG). Their README is in [docs/upstream-README.md](docs/upstream-README.md). Class project for NLP (CS 52570) at Purdue University Northwest, by Justin Meng and Jih Bin Luo Liu.

**The idea in one paragraph.** A search agent such as Search-R1 answers a hard question in rounds. In each round it writes out its reasoning, writes a search query, reads the passages that come back, and repeats until it can answer. Generating all that text one token at a time is where most of its time goes. LatentRAG skips the text. The model fills a few special slots (4 "thought" slots, 16 "query" slots) in one forward pass. The hidden states at the query slots go through a small embedding model, which turns them into a search vector, and that vector goes straight to the retriever. It is trained by imitating a Search-R1 teacher: its query vectors are pulled toward the passages the teacher's text queries found, and the model also learns to decode its slots back into the teacher's text.

![Accuracy against seconds per question for Naive RAG, LatentRAG and the explicit control](assets/port/accuracy_vs_latency.png)

## Results

All numbers are averages over 7 QA benchmarks (NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle), using 1,000 sampled questions per dataset (Bamboogle has only 125), for 6,125 questions in total. Every system sees the same questions and the same retriever.

- **LatentRAG-0.6B reaches 93% of the explicit control's exact match** (0.349 vs 0.374) **and answers 4.5× faster** (0.40 vs 1.79 s per question, 78% less time).
- **The thought and query steps take 0.18 s instead of 1.56 s.** For the control, writing thoughts and queries as text is 87% of its time.
- **The decoding loss matters at this size.** Without it, exact match at step 2,500 falls from 0.321 to 0.177.
- Both clearly beat retrieving once and answering (Naive RAG, 0.156) and answering without retrieval (Direct, 0.032).

### What we compared

| System | What it is |
|---|---|
| **LatentRAG-0.6B** | Qwen3-0.6B-Base + LoRA, trained 3 epochs on 20k Search-R1 trajectories. Reasons and searches through latent slots; queries are vectors. |
| **Explicit control** | Same base model, same data, same 3 epochs, the authors' `SFTModel`. Writes thoughts and queries as text, like the teacher. Our fair comparison. |
| Ablation | LatentRAG trained without the decoding loss (`custom_training.decode_thought=false custom_training.decode_subquery=false`), stopped at step 2,500. |
| Search-R1 7B teacher | The 7B model whose trajectories we trained on. Its scores come from its released test-set runs on the same questions. |
| Naive RAG | Qwen3-0.6B (chat model, thinking off). Retrieves the top 3 passages for the question once, then answers. |
| Direct | Qwen3-0.6B (chat model, thinking off), no retrieval. |

**Metrics.** *EM* means the normalized answer equals a gold answer. *F1* is token overlap with the best gold answer. *Search success* means some passage retrieved at any step contains a gold answer as a substring. Multi-step systems retrieve more passages than Naive RAG, so they score higher on this almost by construction, and short answers like "no" also match inside words like "know". *Teacher overlap* is the share of the teacher's retrieved passages that the system also retrieved. *Retrieval steps* is the average number of search rounds. *s / question* is wall-clock time. LatentRAG and the control ran one question at a time; the two baselines ran in batches, so their times aren't comparable here (see the latency benchmark below).

<!-- table: full_eval_macro -->
| System | EM | F1 | Search success | Teacher overlap | Retrieval steps | s / question |
|---|---|---|---|---|---|---|
| Teacher, Search-R1 7B | 0.434 | 0.515 | 0.611 | — | 2.42 | — |
| **Control (explicit), final** | 0.374 | 0.450 | 0.580 | 0.749 | 2.34 | 1.81 |
| **LatentRAG-0.6B, final** | 0.349 | 0.416 | 0.546 | 0.478 | 2.54 | 0.40 |
| LatentRAG, step 2,500 | 0.321 | 0.389 | 0.523 | 0.427 | 2.31 | 0.36 |
| LatentRAG, step 1,300 | 0.243 | 0.300 | 0.389 | 0.252 | 3.10 | 0.46 |
| Ablation (no decoding loss), step 2,500 | 0.177 | 0.221 | 0.262 | 0.113 | 2.89 | 0.43 |
| Ablation (no decoding loss), step 1,300 | 0.086 | 0.126 | 0.058 | 0.000 | 3.95 | 0.54 |
| Control, step 2,500 | 0.364 | 0.441 | 0.573 | 0.744 | 2.27 | 1.80 |
| Control, step 1,300 | 0.363 | 0.439 | 0.576 | 0.748 | 2.40 | 1.92 |
| Naive RAG, Qwen3-0.6B | 0.156 | 0.216 | 0.443 | — | 1.00 | — |
| Direct, Qwen3-0.6B | 0.032 | 0.096 | — | — | 0 | — |

![Exact match per dataset for the teacher, the control, LatentRAG and Naive RAG](assets/port/em_by_dataset.png)

LatentRAG beats the control on HotpotQA. It trails most on Bamboogle, the smallest set at 125 questions, so each question there moves EM by 0.008.

<details>
<summary>Exact match per dataset, every system</summary>

<!-- table: full_eval_em_by_dataset -->
| System | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| Teacher, Search-R1 7B | 0.446 | 0.624 | 0.496 | 0.430 | 0.456 | 0.203 | 0.384 |
| Control (explicit), final | 0.392 | 0.523 | 0.460 | 0.363 | 0.417 | 0.156 | 0.304 |
| LatentRAG-0.6B, final | 0.376 | 0.512 | 0.440 | 0.377 | 0.385 | 0.129 | 0.224 |
| LatentRAG, step 2,500 | 0.344 | 0.474 | 0.438 | 0.350 | 0.331 | 0.094 | 0.216 |
| LatentRAG, step 1,300 | 0.273 | 0.325 | 0.346 | 0.264 | 0.284 | 0.050 | 0.160 |
| Ablation (no decoding loss), step 2,500 | 0.187 | 0.279 | 0.195 | 0.175 | 0.249 | 0.028 | 0.128 |
| Ablation (no decoding loss), step 1,300 | 0.055 | 0.068 | 0.079 | 0.105 | 0.259 | 0.006 | 0.032 |
| Control, step 2,500 | 0.389 | 0.518 | 0.458 | 0.343 | 0.396 | 0.147 | 0.296 |
| Control, step 1,300 | 0.382 | 0.515 | 0.463 | 0.353 | 0.387 | 0.150 | 0.288 |
| Naive RAG, Qwen3-0.6B | 0.179 | 0.333 | 0.354 | 0.099 | 0.059 | 0.022 | 0.048 |
| Direct, Qwen3-0.6B | 0.009 | 0.016 | 0.013 | 0.061 | 0.124 | 0.000 | 0.000 |

</details>

### Where the time goes

`src/evaluate_with_step_wise_time.py` times each stage for one question at a time, with nothing else on the GPU: 100 sampled questions per dataset (700 in all). EM in this table is on that smaller sample, so it is noisier than the main table.

![Seconds per question split into stages for each system](assets/port/latency_breakdown.png)

<!-- table: latency_macro -->
| System | Read prompt | Thoughts | Queries | Retrieval | Answer | Decode latents | **Total** | EM |
|---|---|---|---|---|---|---|---|---|
| LatentRAG-0.6B | 0.056 | 0.114 | 0.065 | 0.097 | 0.058 | — | **0.397** | 0.373 |
| LatentRAG + latent decoding | 0.056 | 0.115 | 0.066 | 0.091 | 0.058 | 0.553 | **0.947** | 0.373 |
| Control (explicit) | 0.053 | 1.261 | 0.298 | 0.116 | 0.053 | — | **1.787** | 0.409 |
| Naive RAG | 0.079 | — | — | 0.045 | 0.068 | — | **0.195** | 0.163 |

Seconds per question. The total is wall-clock time, so it runs a few milliseconds over the sum of the stages. "Decode latents" turns LatentRAG's thoughts and queries back into text so a person can read them. Answering doesn't need it. Retrieval is 0.05 to 0.12 s for every system, small enough that running the index on CPU doesn't change the comparison.

<details>
<summary>Total seconds per question, per dataset</summary>

<!-- table: latency_total_by_dataset -->
| System | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle |
|---|---|---|---|---|---|---|---|
| LatentRAG-0.6B | 0.309 | 0.331 | 0.313 | 0.425 | 0.476 | 0.495 | 0.427 |
| LatentRAG + latent decoding | 0.732 | 0.968 | 0.703 | 1.009 | 1.060 | 1.184 | 0.971 |
| Control (explicit) | 1.347 | 1.606 | 1.191 | 2.023 | 2.251 | 2.424 | 1.664 |
| Naive RAG | 0.212 | 0.186 | 0.179 | 0.228 | 0.193 | 0.188 | 0.177 |

</details>

### How the models learned

![Exact match at steps 1,300, 2,500 and 3,798 for the control, LatentRAG and the ablation](assets/port/checkpoints.png)

The control reaches 0.363 after one epoch and adds only 0.011 more. LatentRAG climbs from 0.243 to 0.321 to 0.349, so its third epoch still helps even though its held-out answer loss stopped improving around step 1,400. Without the decoding loss, retrieval barely works at step 1,300 (search success 0.058, teacher overlap 0.000), and the model keeps searching until it hits the 4-round limit.

The control's text queries retrieve 75% of the teacher's passages, and LatentRAG's query vectors retrieve 48%. Its accuracy is close to the control's anyway, so it finds different evidence that works about as well.

### Compared with the paper

The paper's Table 1 uses the same retriever and the full test sets. Its average EM: Direct 17.81, Naive RAG 25.67, Search-R1 teacher 42.47, LatentRAG (Qwen2.5-7B) 43.46. Average latency was 593 ms for LatentRAG against 5,372 ms for the teacher. At 7B, LatentRAG slightly beats its teacher. At 0.6B it keeps 80% of the teacher's EM (0.349 vs 0.434 on our sample, where the teacher scores close to its full-test 42.47). In the paper, Naive RAG gets 59% of LatentRAG's EM; here it gets 45%, so multi-step retrieval matters more for a small model. The paper has no text-reasoning model of the student's size, so the comparison with the control is ours.

### Limits of these results

- One training run per system, one seed, and 1,000 questions per dataset (125 for Bamboogle). We report no confidence intervals. Differences of about 0.01 EM between systems are within noise.
- The retriever's recall (0.983 against exact search, below) was measured with text-encoded questions, which is what the control and Naive RAG send. LatentRAG's query vectors were not checked. To check them, run an eval with `++data.save_subquery_embeddings=true` and pass the saved `*_subquery_embeddings.npy` to `tools/check_retriever_recall.py --embeddings`.
- Times are from one 8 GB consumer GPU, with the retriever on CPU. Absolute numbers will differ on other hardware; the ratios between systems are the meaningful part.
- The control and LatentRAG hold out 256 trajectories each for validation during training. Each loader takes them from its own filtered list, so the two held-out sets may differ by a trajectory or so. This doesn't affect the test scores.

## What we had to change to fit in 8 GB

The details, with every measurement, are in [docs/port-notes.md](docs/port-notes.md). In short:

1. **A third model didn't fit.** Training keeps the LLM, a trainable embedding model, and a frozen copy of the embedding model that only produces target vectors for the alignment loss. With all three on the card, the first step ran out of memory. Those target vectors never change, so `tools/build_reference_cache.py` computes them once (about 1 GB on disk) and training reads them from disk. With the cache, a short run peaked at 6,777 MiB of the card's 8,151 MiB, and a test on the longest trajectories at about 7.5 GB.
2. **The search index didn't fit.** The authors' retriever keeps 21M passage vectors (43 GB) in GPU or CPU memory. We serve the same REST API from a 3 GB FAISS IVF-PQ index on the CPU. The candidates it finds are then re-scored exactly against the original vectors, which are read from disk. Recall@3 against exact search is 0.983, at about 45 ms per query.
3. **Newer libraries.** The run uses transformers 5.20.2, with PyTorch SDPA instead of flash-attention and no DeepSpeed (its import needs a CUDA toolkit). Supporting that took a few small fixes, listed in the port notes.

```mermaid
flowchart LR
    Q["Question"] --> LLM["Qwen3-0.6B-Base + LoRA<br/>fills 4 thought and 16 query slots"]
    LLM -- "query slots" --> EMB["Qwen3-Embedding-0.6B + LoRA<br/>turns them into one vector"]
    EMB -- "vector, no text" --> SRV["Retrieval server (CPU)<br/>IVF-PQ, then exact re-ranking"]
    SRV -- "top 3 passages" --> LLM
    LLM -- "after up to 4 rounds" --> A["Answer"]
```

![Recall@3 against the number of IVF lists searched, with and without exact re-ranking](assets/port/retriever_recall.png)

We also fixed a bug in the authors' latency code: the step-wise Naive RAG path dropped the first token of every answer ("Brown." for "James Brown."), which gave it 0.011 EM. Fixed, it matches the accuracy path exactly (0.163 on the same questions).

## Reproduce

### Requirements

- Linux x86_64 with an NVIDIA GPU and a driver for CUDA 12.8. We used one 8 GB card (RTX 50-series, `sm_120`) and 32 GB RAM. The pinned packages (vLLM, Triton, the CUDA wheels) don't install on macOS or Windows.
- Disk: about 70 GB for data, plus up to 85 GB per training run: the config keeps a 2.2 GB checkpoint every 100 steps. Delete the ones you don't need after the run.
- Training needs the GPU to itself. The retrieval server needs about 5 GB RAM, plus 1.3 GB of GPU in text mode.

### Install

```bash
git clone https://github.com/JM3927/LatentRag-Reimplementation-0.6B.git
cd LatentRag-Reimplementation-0.6B
uv venv -p 3.10 .venv
source .venv/bin/activate
uv pip install --no-deps -r requirements-qwen3.txt   # exact versions; see the note at the top of the file
source env.sh                                       # every new shell: venv, PYTHONPATH, offline wandb (env.fish for fish)
```

`--no-deps` is needed: the file is a freeze of the working environment, and a resolving install fails because vLLM 0.17.1 declares `transformers<5` while the port runs on 5.20.2. We checked this install on a clean Linux machine without a GPU (every module imports, the tests pass). We have not checked a full training run on a fresh machine.

### Data

`data/` is gitignored and can be a symlink to a bigger disk. Run these from the repo root. The models (Qwen3-0.6B-Base, Qwen3-0.6B, Qwen3-Embedding-0.6B, ~2.5 GB) download on first use.

| Path under `data/` | Size | How to get it | Needed for |
|---|---|---|---|
| `corpus/wiki18_100w.jsonl` | 14 GB | `bash scripts/preprocessing/download_corpus.sh` (needs `unzip`) | everything |
| `corpus/wiki18_100w_qwen3-embedding-0.6b_fp16_shard/` | 43 GB | `hf download zhengyijia142/wiki18_100w_qwen3-embedding-0.6b_fp16_shard --repo-type dataset --local-dir data/corpus/wiki18_100w_qwen3-embedding-0.6b_fp16_shard` | index build, server re-ranking, reference cache |
| `qa_data/` | 0.7 GB | `bash scripts/preprocessing/download_qa_data.sh` | evaluation |
| `reasoning_steps/` | 6.3 GB | `hf download zhengyijia142/SearchR1_AutoRefine_reasoning_steps_qwen3-embedding-0.6b --repo-type dataset --local-dir data/reasoning_steps` | training subset; teacher row and teacher overlap |
| `reasoning_steps_subset20k/` | 0.5 GB | `python tools/make_subsets.py --no-full` | training |
| `reference_cache/subset20k_qwen3-embedding-0.6b/` | 1.1 GB | `python tools/build_reference_cache.py` (~2.5 min, GPU) | training |
| `corpus/ivfpq/` | 2.9 GB | `hf download LatentRAG/wiki18_100w_qwen3-embedding-0.6b_ivfpq --repo-type dataset --local-dir data/corpus/ivfpq` (private; ask to join the `LatentRAG` org), or build it with `python tools/build_ivfpq.py` (1–3 h, CPU) | retrieval server |
| `runs/main/` | 1.6 GB | `hf download LatentRAG/LatentRAG-Qwen3-0.6B --local-dir data/runs/main` (private), or train your own | evaluation |

The shared model has the final weights (step 3,798) at the top level and `checkpoint-1300/`. It has no optimizer state, so it can't be used to resume training.

### Evaluate the trained model

```bash
# 1. retrieval server (keep it running; ~10 s to start, serves on 127.0.0.1:8001)
bash scripts/launch_retriever_server/launch_qwen3-embedding-0.6b_ivfpq.sh

# 2. in another shell: LatentRAG, the control (if you trained one) and the baselines
bash scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh data/runs/main ++data.sampling=1000
bash scripts/evaluation/eval_sftmodel_qwen3-0.6b-base.sh data/runs/control ++data.sampling=1000
bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh naive_rag ++data.sampling=1000
bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh direct ++data.sampling=1000

# 3. the teacher's scores on the same questions, and teacher overlap
python tools/teacher_row.py --sampling 1000
python tools/score_teacher_overlap.py data/runs/main/evaluation_output --sampling 1000
```

Results land in `<run>/evaluation_output/`, one JSON file per dataset. A file that already exists is skipped, so an interrupted eval can be restarted. LatentRAG only sends vectors, so for it alone the server can start with `ivfpq.load_encoder=false` to save 1.3 GB of GPU. For the latency benchmark, put `LATENCY=1` in front of an eval command (Naive RAG only, among the baselines), add `++data.sampling=100`, and for LatentRAG's decode-latents row also set `BATCH_LATENT_DECODING=true`.

### Train

```bash
python tools/make_subsets.py --no-full        # ~20k-trajectory subset (CPU)
python tools/build_reference_cache.py         # target vectors (GPU, ~2.5 min); fails loudly if they don't match
RUN_DIR=data/runs/main bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh      # ~17 h
RUN_DIR=data/runs/control bash scripts/training/train_sftmodel_qwen3-0.6b-base_qwen3-embedding-0.6b.sh    # ~6 h
RUN_DIR=data/runs/ablation-nodecode bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh \
    custom_training.decode_thought=false custom_training.decode_subquery=false                           # stop after checkpoint-2500
```

To resume, stop with Ctrl-C and rerun the same command with the same `RUN_DIR`. It continues from the newest complete checkpoint, with the same batch order. It refuses a folder whose checkpoints were trained with different settings, so the ablation can't continue the main run by mistake. Extra Hydra overrides go at the end; keys not already in the config need a leading `+`. `python tools/smoke_test_gpu.py` checks that the card can run the LLM half of a training step.

The ablation keeps the main run's 3-epoch schedule and is stopped at step 2,500. Training it for 2 epochs instead would change the learning-rate decay, and the comparison with the main run's checkpoints would then mix in the schedule.

### Rebuild the tables and figures

The numbers above live in `results/*.csv`. `tools/summarize_eval.py` rebuilds those CSVs from the `evaluation_output/` folders, and `tools/make_figures.py` draws `assets/port/*.png` and prints the tables in this README.

```bash
python tools/summarize_eval.py --sampling 1000 --teacher-overlap --out results/full_eval \
    "Control (explicit), final=data/runs/control/evaluation_output" \
    "LatentRAG-0.6B, final=data/runs/main/evaluation_output"          # ...one LABEL=folder per system
python tools/make_figures.py           # figures
python tools/make_figures.py --tables  # Markdown tables to paste here
```

### Tests

```bash
uv pip install -r requirements-dev.txt
pytest          # under a minute on CPU; no GPU, data or downloads needed
ruff check .
```

The tests run the retrieval server, index builder, reference cache, data tools, resume logic, configs, scripts and metric definitions on small synthetic data. They also check that every table in this README matches `results/`. They don't train or evaluate a model; the GPU runs above are the test of that.

## Repository layout

| Path | What's there |
|---|---|
| `src/` | The authors' training, evaluation, model and retriever code, plus the port's additions: `retriever/ivfpq_retriever.py` and `launch_retriever_server_ivfpq.py` (CPU retrieval server), `reference_cache.py`, `resume.py`, `eval_files.py`, `retriever/shards.py` |
| `tools/` | The port's command-line tools: data subset, reference cache, index build, recall check, teacher row and overlap, result tables, figures, GPU smoke test |
| `config/` | Hydra configs. The port's are the `*qwen3-0.6b*` files, `retriever_server_ivfpq.yaml` and `gpu_env/*/gpu_1_8g.yaml` |
| `scripts/` | Shell entry points. The port's are under `training/`, `evaluation/` and `launch_retriever_server/` with `qwen3-0.6b` or `ivfpq` in the name |
| `results/` | Every reported number, as CSV |
| `assets/port/` | The figures in this README |
| `tests/` | CPU tests |
| `docs/port-notes.md` | Full notes on the port: every change from the authors' code, the memory and retrieval-server measurements, the training runs, the project log |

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

The QA datasets come from [FlashRAG](https://github.com/RUC-NLPIR/FlashRAG); the authors generated the teacher trajectories with [Search-R1](https://github.com/PeterGriffinJin/Search-R1). MIT License, as for the original ([LICENSE](LICENSE)).
