# Port notes: LatentRAG on Qwen3-0.6B, one 8 GB GPU

These are the working notes behind the [main README](../README.md): the changes from the authors' code, the measurements behind each design choice, the training runs, and the project log. Commands assume the repo root and `source env.sh`.

Contents: [Changes from the authors' code](#changes-from-the-authors-code) · [Environment](#environment) · [GPU memory: the reference cache](#gpu-memory-the-reference-embedding-cache) · [Retrieval server](#retrieval-server-ivf-pq-with-exact-re-ranking) · [Training runs](#training-runs) · [Gate 2](#gate-2-smoke-eval-2026-12-03) · [Evaluation notes](#evaluation-notes) · [Project log](#project-log) · [Open issues](#open-issues)

## Changes from the authors' code

The authors' code is commit `c2a3680`. Everything after it is ours.

| Where | What changed and why |
|---|---|
| `config/latentrag_qwen3-0.6b-base.yaml` | The authors' 3B config, with every setting from their 7B training script moved into the file: 4 thought and 16 query tokens, `kl_rank_loss`, temperature 0.03, trainable embedding model with LoRA, `share_encoder: false`. On top of that: Qwen3-0.6B-Base, `sdpa` attention, no DeepSpeed, 3 epochs, warmup 100, a full checkpoint every 100 steps, and `reference_cache_path`. |
| `config/gpu_env/latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b/gpu_1_8g.yaml` | Micro-batch 1 × 16 gradient accumulation, learning rate 1e-4. |
| `config/sftmodel_qwen3-0.6b-base.yaml`, `config/direct_infer_qwen3-0.6b.yaml`, `config/few_shot_rag_qwen3-0.6b.yaml` and their `gpu_1_8g.yaml` | The explicit control (adapted from the authors' 0.5B `SFTModel` config, max length 3,000 like LatentRAG, which keeps the same 20,499 trajectories) and the two baselines on `Qwen/Qwen3-0.6B` with thinking off. |
| `scripts/training/*qwen3-0.6b*`, `scripts/evaluation/*qwen3-0.6b*` | One-GPU training (requires `RUN_DIR`, resumable) and evaluation against the IVF-PQ server (`LATENCY=1` for the step-wise benchmark), without the authors' slurm and `GLOBAL_DATA_PATH` logic. |
| `src/train.py`, `src/train_sft.py`, `src/resume.py` | `RUN_DIR` fixes the output folder. Rerunning resumes from the newest complete checkpoint, refuses a checkpoint trained with other settings, and replays the epoch's reshuffle so the batch order matches. Loads the reference cache when configured. |
| `src/trainer.py` | Every save also writes `trainable_state.pt` (all trainable tensors), and `_load_from_checkpoint` restores from it, because the stock loader can't read this model's checkpoints. `self.args.save_safetensors` became `getattr(..., True)`: transformers 5 removed the argument, and every checkpoint save crashed with `AttributeError`. The unused DeepSpeed import is gone. |
| `src/model/latentrag.py`, `src/reference_cache.py`, `tools/build_reference_cache.py` | The reference-embedding cache ([below](#gpu-memory-the-reference-embedding-cache)). |
| `src/dataset.py`, `src/dataset_sft.py` | Apply `data.min_seq_length`. It was in the configs but never used; we used it to memory-test the longest trajectories. |
| `src/retriever/ivfpq_retriever.py`, `src/launch_retriever_server_ivfpq.py`, `config/retriever_server_ivfpq.yaml`, `tools/build_ivfpq.py`, `tools/check_retriever_recall.py` | The CPU retrieval server ([below](#retrieval-server-ivf-pq-with-exact-re-ranking)). |
| `src/evaluate.py`, `src/evaluate_with_step_wise_time.py` | Skip the local frozen reference encoder when the retriever is the REST server, which encodes on its side (the local copy cost ~1.2 GB of GPU). Question sampling and output names come from `src/eval_files.py`. `wandb.Api()` is created only when uploading, so eval runs without a wandb login. |
| `src/model/direct_infer.py`, `src/model/few_shot_rag.py` | Optional `model.enable_thinking`, passed to the chat template (Qwen3 thinks by default). `return_dict=False` where a prompt is tokenized, because transformers 5 returns a `BatchEncoding`. In the step-wise path, `Few_Shot_RAG` no longer drops the first answer token, and an answer that ends at once is empty. |
| `tools/make_subsets.py`, `tools/teacher_row.py`, `tools/score_teacher_overlap.py`, `tools/summarize_eval.py`, `tools/make_figures.py` | Training subset, teacher scores on the sampled questions, teacher overlap, result tables and figures. |
| `requirements-qwen3.txt`, `env.sh`, `env.fish` | Exact package versions; per-shell environment. |
| The authors' files under `src/` (about 50) | Unused imports removed (ruff), so three DeepSpeed-only modules import without DeepSpeed; an undefined name fixed in `searchr1_draft_sft_model.py`; `model_class in ("LatentRAG")` (a substring test on a string) replaced by `==`. |
| `scripts/preprocessing/download_corpus.sh`, `download_qa_data.sh` | `cd` to the repo root from wherever they're run (they assumed `scripts/preprocessing/`). |
| Top-level `*.py` tools | Moved to `tools/`, each with a `main()`, runnable from any folder. |

## Environment

- Python 3.10. The authors' `install.sh` minus flash-attn and DeepSpeed, plus `faiss-cpu`. Exact versions are in `requirements-qwen3.txt`. Install with `uv pip install --no-deps -r requirements-qwen3.txt`.
- **transformers 5.20.2**, not the 4.57.6 that `install.sh` pins. vLLM 0.17.1 declares `transformers<5`, so a resolving install of the file fails. Hence `--no-deps`. vLLM has to be installed anyway: `src/llm_tools/safe_loader.py`, which every model imports, imports it. The port never generates with it (`use_vllm: false` in every 8 GB config).
- PyTorch 2.10, the CUDA 12.8 build on PyPI, which supports Blackwell (`sm_120`).
- **No flash-attn:** PyTorch SDPA everywhere (`attn_implementation: "sdpa"` for the LLM and the embedding models).
- **No DeepSpeed:** importing it needs a CUDA toolkit (`CUDA_HOME`), and the trainer's only DeepSpeed import was unused.
- wandb runs offline (`WANDB_MODE=offline`).
- A fresh `uv venv` has no `setuptools`, and one import path needs it, so the file pins it. A `pip freeze` leaves it out.

## GPU memory: the reference-embedding cache

**Problem (2026-11-23).** The first overfit test ran out of memory on its first training step. LatentRAG training keeps three Qwen3-0.6B-sized models on the GPU in bf16:

- the LLM;
- the trainable embedding model;
- a *frozen* copy of the embedding model (`share_encoder: false`), whose only job is to produce target vectors for the alignment loss.

Their weights alone take ~3.6 GB. The LLM forward pass, mostly 151k-vocabulary logits over up to 3,000 tokens, brought allocation to 5.9 GB. The frozen copy's encoding of the step's ~50–70 passages then failed with 87 MB free. The first optimizer step would have added another ~0.9 GB (gradients and AdamW state for the trainable token-embedding table). Cutting `max_seq_length` to 2,048 saves ~0.5 GB, which would not have been enough.

**Fix.** The frozen encoder's outputs never change, so they are computed once and read from disk:

- **Passages.** The released index shards *are* the frozen Qwen3-Embedding-0.6B's passage vectors. The authors' `src/preprocessing/build_index.py` computed them in fp32 and stored them in fp16. `chunk_id` = corpus line = index row for all 21,015,324 passages, so the cache copies the rows the training subset uses.
- **Subqueries.** Encoded once by the exact encoder `train.py` would build: same Hydra config, bf16, max length 256, same instruction prefix.
- **Training** reads both through `src/reference_cache.py` and never loads the frozen encoder. That frees ~1.2 GB plus its activations, and skips ~50–70 passage encodings per step.

For the ~20k subset that is 37,311 subqueries and 475,406 passages, about 1 GB on disk. The build takes about 2.5 minutes with nothing else on the GPU: 20 s for passages from the shards, 76 s for subqueries on the GPU.

**Check.** The builder re-encodes 2,000 random training passages with the frozen encoder and compares them with the cached rows. The numbers go in the cache's `meta.json`. If the mean cosine is below 0.99, the build exits with an error, and training refuses that cache unless it was built with `--force`.

| Check (built 2026-11-23, 2,000 passages) | Result |
|---|---|
| Cosine, cached row vs freshly encoded (mean / 1st percentile / min) | 0.99987 / 0.99982 / 0.9868 |
| Passages below 0.98 | 0 |
| Teacher target distribution at temperature 0.03, KL(fresh ‖ cached) | 0.00021 |
| Same top-1 passage under both | 99.1% |

The cosine rows are the real test. The KL and top-1 rows score random subqueries against groups of 18 *sampled* passages, not each subquery's own 3 positives and 15 hard negatives. Real training groups are harder to tell apart, so those two rows are a rough guide only.

**Result.** With the cache, a short run on 64 trajectories (micro-batch 1, three optimizer updates, `PYTORCH_ALLOC_CONF=expandable_segments:True`) peaked at **6,777 MiB of 8,151 MiB**, including ~470 MiB used by the desktop. A memory test on the longest trajectories peaked at about 7.5 GB. Without the cache, training ran out of memory on step 1.

**Differences from the original behaviour.** Passage targets come from fp32 encoding (the index) instead of on-the-fly bf16, and aren't truncated at 256 tokens. Wiki-18 passages are ~100 words, so truncation is rare. The alignment loss, its negatives and everything else are unchanged. `retriever.reference_cache_path=null` goes back to the on-GPU frozen encoder. A different training set needs its own cache:

```bash
python tools/build_reference_cache.py --src data/reasoning_steps_correct --out data/reference_cache/correct_qwen3-embedding-0.6b
DATA_PATH=$PWD/data/reasoning_steps_correct RUN_DIR=data/runs/full bash scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh \
    retriever.reference_cache_path=data/reference_cache/correct_qwen3-embedding-0.6b
```

`DATA_PATH` picks the training files; the cache only supplies their target vectors.

## Retrieval server: IVF-PQ with exact re-ranking

The authors' server (`src/launch_retriever_server.py` with `TorchRetriever`) keeps all 21M fp16 passage vectors (43 GB) in GPU or CPU memory, and loads the 14 GB corpus as Python objects. Neither fits on an 8 GB GPU with 32 GB RAM. `src/launch_retriever_server_ivfpq.py` serves the **same REST API**: `GET /retriever_info`, and `POST /retrieve` in `text` or `embedding` mode, with the same response format and chunk ids. So `RESTRetriever` and the eval scripts work unchanged with `retriever.base_url=http://127.0.0.1:8001`. For each query it:

1. encodes the question with Qwen3-Embedding-0.6B (text mode only) and L2-normalizes it;
2. takes 300 candidates from the CPU FAISS IVF-PQ index (`tools/build_ivfpq.py`: 16,384 lists, 128-byte codes, 2.9 GB), searching 2,048 of the 16,384 lists;
3. re-scores those candidates exactly against the original fp16 shard vectors, which it reads from disk with `pread` (readahead off, 32 threads), and returns the top k;
4. reads passage text by byte offset into the jsonl. The 168 MB offset table is built on first start in ~10 s.

The scores are cosines, as in the original. They are computed in fp32 rather than the original's fp16, so they agree to about 1e-3 and near-ties can swap order. The released shard vectors are not unit length (mean norm ~104); the original L2-normalizes them on load, and so does the builder.

Memory: ~5 GB RAM, plus ~1.3 GB GPU for the query encoder. With `ivfpq.load_encoder=false` the encoder isn't loaded and only embedding mode works.

**Recall against exact search.** `tools/check_retriever_recall.py --n 1000 --seed 1` uses 1,000 eval-set questions, 200 each from NQ test, HotpotQA dev, 2Wiki dev, MuSiQue dev and PopQA test. Ground truth is brute force over all 21M vectors.

<!-- table: retriever_recall -->
| Lists searched (nprobe) | recall@3, re-ranking 300 | top-1 same as exact | recall@3, PQ scores only |
|---|---|---|---|
| 256 | 0.914 | 0.937 | 0.605 |
| 512 | 0.954 | 0.968 | 0.615 |
| 1,024 | 0.974 | 0.980 | 0.619 |
| 2,048 (server default) | **0.983** | 0.987 | 0.621 |

The pass mark was 0.95. An earlier setting (64 lists, 100 candidates) gave only 0.79, even though 99.5% of passage vectors, used as queries, found themselves first. Real question vectors sit much farther from their passages, so many more lists have to be searched. Re-ranking 1,000 candidates instead of 300 added at most 0.003. Without exact re-ranking, recall stalls at ~0.62 however many lists are searched: the 128-byte codes are too coarse to order close candidates. These questions were encoded as text, which is what the control and Naive RAG send. LatentRAG's query vectors weren't checked (see [Open issues](#open-issues)).

**Latency** (warm, through `RESTRetriever`): ~45 ms for one text query end to end, ~26 ms per query in batches of 128. Two changes got it there:

- Gathering candidate rows by fancy-indexing memory-mapped shards took ~13 s per 19k rows, because each page fault pulled ~128 KB of readahead. `pread` with readahead off cut that to 0.26 s.
- FAISS `parallel_mode=1` splits one query's lists across threads. It cut single-query search from 113 to 18 ms.

The `faiss-cpu` wheel falls back to its generic build ("Could not load library with AVX2 support"). An AVX2 build might be faster, but search is not the bottleneck.

## Training runs

All on the 20,500-trajectory subset: 10,250 correct, well-formed teacher trajectories each from the NQ and HotpotQA train files (seed 42, `tools/make_subsets.py`). The loader keeps 20,499 at max length 3,000 and holds out 256 as a validation set, which leaves 20,243 for training. With 16 trajectories per optimizer step, that is 1,266 steps per epoch and 3,798 for 3 epochs.

### Main run (2026-11-23 to 24)

3 epochs, uninterrupted, **16 h 45 min** (15.9 s per step). Final train loss 0.96. Validation every 200 steps:

<!-- table: training_main_run -->
| Validation metric | Start | Step 1,800 | End (3,798) |
|---|---|---|---|
| Total loss | 16.29 | 1.78 | **1.54** |
| Alignment top-1 accuracy | 0.07 | 0.64 | **0.71** |
| Alignment KL-rank loss | 1.84 | 0.53 | **0.44** |
| Subquery self-decoding accuracy | 0.24 | 0.88 | **0.90** |
| Answer generation loss | 5.13 | 0.20 | **0.20** |

Alignment top-1 (the search vector picks the same top passage as the teacher's text query) stayed low for the first 800 steps (0.07 to 0.15). It jumped between steps 1,000 and 1,400 (0.25 to 0.54) and was still creeping up at the end. Answer-generation validation loss was ~0.23 by step 400 and flat at ~0.20 from step 1,400, while its train loss kept falling to ~0.10. So epochs 2 and 3 mainly helped alignment.

The final model and `checkpoint-1300` (~1 epoch) are on Hugging Face as `LatentRAG/LatentRAG-Qwen3-0.6B` (private). `checkpoint-600` and `checkpoint-2500` were kept on the training machine. Don't evaluate `checkpoint-600`: its alignment top-1 is only 0.14.

### Explicit control (2026-12-03)

`src/train_sft.py` (`SFTModel`) on Qwen3-0.6B-Base, same subset, 3 epochs: 3,798 steps in **6 h 09 min**, worst-case memory 5.9 GB. Validation loss was lowest at step 2,200 (0.118), then ~0.130 through epoch 3 while train loss fell to ~0.045, which is mild overfitting in epoch 3. Token accuracy 0.961. Kept: final, `checkpoint-1300`, `checkpoint-2500`.

### Ablation without the decoding loss (2026-12-03/04)

The main config with `custom_training.decode_thought=false custom_training.decode_subquery=false`, in its own `RUN_DIR`. It kept the main run's 3-epoch schedule and was stopped after `checkpoint-2500` (5 h 10 min), so the learning rate at each step matches the main run's. A 2-epoch run would be at ~0.51e-4 at step 1,300 (main run ~0.68e-4) and fully decayed by 2,500 (main run ~0.35e-4), which would mix the schedule into the comparison.

Validation alignment top-1, ablation vs main run: 0.189 vs 0.537 at step 1,400, and 0.455 vs 0.641 at step 2,400. Answer-generation loss was about the same. Without decoding, alignment learns much more slowly. Kept: `checkpoint-1300`, `checkpoint-2500`.

## Gate 2 smoke eval (2026-12-03)

Gate 2 was our go/no-go check before the long control and ablation runs: does the main model work at all? 200 sampled questions per dataset (Bamboogle 125), `++data.sampling=200`, through the IVF-PQ server. Macro averages over the 7 datasets.

<!-- table: gate2_macro -->
| System | EM | Cover EM | F1 | Search success | Teacher overlap |
|---|---|---|---|---|---|
| Teacher (Search-R1 7B) | 0.448 | — | 0.529 | 0.631 | — |
| LatentRAG, final (3 epochs) | 0.358 | 0.382 | 0.430 | 0.557 | 0.494 |
| LatentRAG, step 1,300 (1 epoch) | 0.259 | — | — | 0.403 | 0.257 |
| Naive RAG | 0.157 | 0.191 | 0.218 | 0.461 | — |
| Direct | 0.033 | 0.121 | 0.098 | — | — |

**Passed.** The rule, written before the run, was "LatentRAG beats Naive RAG on average EM, with at least 35% overlap with the teacher's top-3 passages". The overlap that was then measured and compared with 0.35 is `overlap_all` from `tools/score_teacher_overlap.py`: the share of all the teacher's passages, from every step, that LatentRAG also retrieved. The script also reports `overlap_first3` (first-step top 3 only), which matches the rule's wording more closely; it wasn't recorded for this run. The one-epoch checkpoint would have failed on overlap (0.257), so most of the gain came in epochs 2 and 3. If the gate had failed, the fallbacks in order were: check the alignment curves, raise the alignment weight, freeze the embedding model and train only the adapter, try 32 query tokens.

Direct's answers are often full sentences (median 13 words on NQ), which costs it exact-match points. Cover EM (gold answer contained in the prediction) is kinder to long answers. It is a substring test, though, so it also credits answers that merely contain a short gold answer such as "no".

## Evaluation notes

- **Same questions everywhere.** `++data.sampling=N` shuffles each eval file with seed 42 and takes the first N (`src/eval_files.py`). `tools/teacher_row.py` and the overlap and summary tools use the same function. A smaller sample is a prefix of a larger one.
- **Metric definitions** (the authors' `src/utils.py`). Answers are normalized: lower case, no punctuation, no articles, single spaces. *EM*: equal to a gold answer. *Cover EM*: a gold answer is a substring of the prediction. *F1*: token overlap with the best gold answer. *Search success*: some passage retrieved at any step contains a gold answer as a substring. Systems that retrieve more passages score higher on search success almost by construction (multi-step systems get ~7–12 passages per question, Naive RAG gets 3), and short gold answers ("no", "yes") match inside other words.
- **Output names** encode sampling, batch size, `batch_subquery_decoding` and vLLM, but not the retriever URL, `top_k`, `nprobe` or `enable_thinking`. With `training.overwrite_output_dir=false`, a rerun with changed settings of those kinds keeps the old file and only logs a warning. Use a different output folder when changing them.
- **Latency stage times** don't add up exactly to the total. The total is wall-clock time per question and includes bookkeeping and HTTP time between stages (3–8 ms).
- **The step-wise Naive RAG fix.** The authors' `Few_Shot_RAG.generate_with_step_wise_time` predicted the answer's first token in its prefill pass and then dropped it ("Brown." for "James Brown."), which gave 0.011 EM. With the token kept, EM on the same 100 questions per dataset equals the accuracy path's exactly (0.163). Timing was unaffected.
- **Direct has no step-wise path**, so `LATENCY=1` works with `naive_rag` only.
- **An answer that ends at once.** If the first predicted token already ends the answer (EOS, or a token containing a newline such as ".\n"), the step-wise Naive RAG path now stops there, as the accuracy path does, instead of generating on. It also feeds the first token back by id and decodes the answer in one go, like the accuracy path; re-encoding the token as text could change an answer that starts with part of a UTF-8 character.
- The aggregated summaries (`full_eval_summary.json`, `latency_summary.json`) and the latency driver script (`data/runs/latency.sh`) are on the training machine under `data/runs/`. `tools/summarize_eval.py` rebuilds the accuracy and latency CSVs from the output folders directly; the Gate 2, recall and training-curve CSVs and the baselines' blank cells were typed in.
- **Retrieval time and the server lock.** Since the refactor, the server starts its retrieval clock after it gets the lock, so time spent waiting behind another client no longer counts. With one client, as in all our runs, nothing changes.
- **Broken query vectors.** The IVF-PQ server gives a zero, NaN or inf search vector no passages and logs a warning; the other queries in the request are unaffected. This differs from the original server, which returns 3 arbitrary passages at score 0 for a zero vector and fails the whole request (HTTP 500) for NaN. Through `RESTRetriever`, a NaN or inf vector never reaches either server: `requests` refuses to encode it, so the eval stops with an error on the client side.

## Project log

**Goal and success criteria**, set before training:

- **minimum**: LatentRAG beats Naive RAG on average EM, and its thought and query stages take under 20% of the control's time;
- **target**: within 10% relative EM of the control, with at least 70% lower end-to-end latency;
- **stretch**: matches or beats the control.

**Outcome:** minimum and target met (6.7% relative EM gap; thought+query time 11.5% of the control's; 77.8% lower latency). Stretch not met.

| Date | Done |
|---|---|
| Nov 23–25 | Port to Qwen3-0.6B (configs, one-GPU training script, resume); training subset; reference cache; overfit, resume and worst-case memory tests; main training run (16 h 45 min); IVF-PQ server with recall@3 0.983, its index shared on Hugging Face (private `LatentRAG` org); setup guide |
| by Dec 3 | Trained model shared on Hugging Face; eval scripts; Direct and Naive RAG baselines; teacher row; teacher-overlap scorer; Gate 2 passed; explicit control trained |
| Dec 3–4 | Ablation trained; full eval of all systems (1,000 questions per dataset); latency benchmark; Naive RAG first-token bug fixed |
| Dec 4 | Write-up drafted |
| Dec 7 | Refactor and review on branch `refactor-qa`: tools moved to `tools/`, CPU test suite, results as CSV with figures, the bug fixes below; four review rounds, logged in [review-log.md](review-log.md) |

**Bugs found and fixed in the Dec 7 review.** None of these affected the reported numbers, as far as we can tell. They would have broken a rerun or a reproduction.

- `requirements-qwen3.txt` could not be installed with dependency resolution, and a fresh venv lacked `setuptools`.
- `evaluate*.py` crashed at import on a machine without a wandb login unless `USE_WANDB=false` was set (the port's eval scripts set it).
- Resume could pick an incomplete checkpoint (save cut off by Ctrl-C), or a pruned one, which silently restarted AdamW and the learning-rate warmup. It could also continue a run with different settings, such as the ablation in the main run's folder, or train on past the end of a finished run and overwrite its final model.
- A stray file such as `shard_index_0001_old.npy` would have shifted every later passage target in the reference cache without an error. The cache build also only warned when its check failed.
- `build_ivfpq.py` reused a saved trained/partial index built with other `--nlist`/`--m` settings, and named the result after the new settings.
- `make_subsets.py` with `--src data/reasoning_steps/` (trailing slash) wrote its output inside the source folder.
- The IVF-PQ server returned HTTP 400 for an empty text query list (the original returns `[]`), and HTTP 500 for a vector of the wrong size. Its retrieval time also included waiting for other clients.
- `score_teacher_overlap.py` silently averaged over whatever datasets it found.
- The step-wise Naive RAG path kept generating after an answer that ended at once, and re-encoded its first token as text, which could change an answer whose first token is part of a UTF-8 character.
- Two bugs in the authors' code: an undefined name in an error message (`searchr1_draft_sft_model.py`), and `model_class in ("LatentRAG")`, which tests substring membership in a string. The second was harmless for every existing model class.

## Open issues

- **Recall of LatentRAG's own queries.** The recall table is for text-encoded questions. To check LatentRAG's search vectors, save them in a fresh output folder (existing result files are skipped, and the file name doesn't record this setting), then compare against exact search (needs the GPU):
  ```bash
  bash scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh data/runs/main ++data.sampling=1000 \
      ++data.save_subquery_embeddings=true "++data.save_path='$PWD/data/runs/main/eval_embeddings'"
  python tools/check_retriever_recall.py --embeddings data/runs/main/eval_embeddings/EVAL_sampled_1000_bs1_nq_test_subquery_embeddings.npy
  ```
- **Clean-machine GPU run.** The pinned install was checked on a clean CPU-only Linux machine (imports and tests). A full GPU training or eval run on a fresh machine hasn't been done.
- **Validation split of the control.** LatentRAG's and the control's loaders each hold out 256 trajectories after their own length filter, so the two validation sets could differ by one trajectory. This only affects the validation curves, not the test results.
- **Answer loss vs alignment.** The answer loss on the validation set stopped improving around step 1,400 while alignment kept improving. A future run could weight alignment higher.
- **Full data.** Training on all correct trajectories instead of the 20k subset needs `DATA_PATH` and its own reference cache ([recipe above](#gpu-memory-the-reference-embedding-cache)), and time grows with the data (16.75 h for 20k × 3 epochs).
- **Gradient scaling at epoch ends.** The authors' `training_step` divides the loss by the configured accumulation steps. The last update of each epoch has only 3 micro-batches (20,243 mod 16), so its gradient is scaled by 3/16. That affects 3 of 3,798 updates.
