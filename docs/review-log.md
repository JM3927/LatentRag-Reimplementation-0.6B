# Review log

How the `refactor-qa` branch was checked, what was found, and what was done about it. The fixes themselves are described in [port-notes.md](port-notes.md#project-log); this file is the audit trail.

## How the review worked

Rounds 1 and 2 used review agents that each read one part of the code (retrieval, training, evaluation, setup and docs) and reported problems with evidence. Their findings were checked by hand before anything was changed.

From round 3 on, finding and judging were split between different agents, so no agent graded its own work:

1. **Finders** read one area each. Every finding had to cite the code and, where possible, include a script that reproduces the problem against the repo's real code. The finders worked on copies and never edited the repo.
2. **Evaluators**, separate agents that hadn't seen the finders' reasoning, started from the assumption that each finding might be wrong. They re-read the cited code, checked that the scenario can happen on a path someone actually runs, and reproduced it with their own scripts. For "the tests miss this" findings, they had to show a broken version of the code that the whole test suite lets through. Verdicts: **valid**, **partial** (real, but the mechanism or severity was wrong), **not a bug** (accurate but intended or harmless), or **invalid** (the code doesn't do that).
3. Only valid and partial findings were fixed, each with a test that fails on the broken version where that is possible.

No GPU or real data was available to any reviewer, so everything was checked on CPU with small synthetic data. GPU runs on the training machine are still needed to confirm training and evaluation end to end.

## Rounds 1 and 2

Round 1 found about 30 issues. Round 2 (one code reviewer, one documentation reviewer) found 6 code issues and about 35 documentation corrections. The ones that mattered are listed under "Bugs found and fixed in the Dec 7 review" in [port-notes.md](port-notes.md#project-log). Round 2 also caught two regressions introduced by round 1's own fixes: a relative `RUN_DIR` resolving against the wrong folder, and a NaN query vector failing a whole eval file. Both were fixed.

## Round 3

4 finders, 3 evaluators. 25 findings; 24 valid, 1 not a bug. Several were found independently by two finders (marked "same as"). Severity is the evaluator's.

| ID | Finding | Verdict | Severity | Fixed in |
|---|---|---|---|---|
| F3-1, F4-1 (same) | Rebuilding the results as the README said overwrote the CSV without the Teacher row, and `make_figures` then crashed | valid | major | `a57403e`: `summarize_eval` updates rows instead of overwriting; `--teacher-row` |
| F3-2, F4-2 (same) | LatentRAG's two latency runs (with and without decoding to text) share a folder, and `summarize_eval --latency` refused it with wrong advice | valid | major (F3-2), minor (F4-2) | `a57403e`: `--decoding-label`, decoding filter in `find_eval_outputs` |
| F3-3, F4-3 (same) | `summarize_eval`'s examples used labels `make_figures` doesn't look up | valid | minor | `a57403e` |
| F3-4 | No way to pick a full-test-set run next to a sampled one; a train-split file collided with the test file | valid | minor | `a57403e`: `--sampling 0`, split filter |
| F3-5 | A test's rounding tolerance (0.0006) was tighter than rounding allows (0.001) | valid | minor | `a57403e` |
| F3-6 | Figure titles hard-coded "93% … 22%" and a trend claim; axis limits fixed | valid | minor | `a57403e`: titles computed from the CSVs |
| F3-7 | The teacher-row test didn't check which questions are picked | valid | minor | `a57403e` |
| F3-8, F4-9 (same) | The "columns match" test never ran `summarize_eval` | valid | minor | `a57403e`: end-to-end rebuild tests |
| F3-9 | An apostrophe in a path breaks Hydra's quoting in the eval scripts | not a bug | none | — (fails at startup before any work; nothing promises such paths work) |
| F2-1 | The resume check missed a change of training data folder, split size, `n_bins` or `top_k` | valid | minor | `a57403e` |
| F2-2 | The resume check missed `max_steps`, weight decay, gradient clipping and optimizer changes, which silently change the learning-rate curve | valid | minor | `a57403e` |
| F4-4 | `ruff.toml`'s comment gave a lint command that doesn't actually check the authors' files | valid | minor | `a57403e` |
| F4-5 | The moved upstream README linked `LICENSE` relative to `docs/` | valid | minor | `a57403e` |
| F4-6 | "62 GB to evaluate" left out the 6.3 GB the teacher scores need | valid | minor | `a57403e` |
| F4-7 | The GPU smoke test skipped the output layer, the part that dominates memory | valid | minor | `a57403e`: full-vocabulary loss at micro-batch 1 |
| F4-8 | None of the documented ways to train on other data worked (`DATA_PATH` undocumented, `+` rule wrong for keys the script sets) | valid | minor | `a57403e` |
| F1-1 | Docs and a comment claimed zero/NaN query vectors get no passages "as with the original server"; the original returns arbitrary passages or HTTP 500 | valid | minor | `5d08e9a`: documented as a deliberate difference |
| F1-2 | A missing first shard (`shard_index_0000.npy`) passed the shard listing | valid | minor | `5d08e9a` |
| F1-3 | No test sent more queries than one retrieval batch | valid | minor | `5d08e9a` |
| F1-4 | No test for the `--m` check, the `partial.index` check, or that index building really resumes | valid | minor | `5d08e9a` |
| F1-5 | Nothing tested the real REST client against the server, or how retrieval time is measured | valid | minor | `5d08e9a` |

## Round 4

2 finders: one on round 3's fixes, one reviewing the whole branch as a pull request, looking for anything that would make the next GPU run fail or change without warning. 2 evaluators. 10 findings: 7 valid, 3 partial. All minor; none affects the reported numbers. Fixed in the commit after `5d08e9a`.

| ID | Finding | Verdict | Severity | What was done |
|---|---|---|---|---|
| G1-1 | Rebuilding the "LatentRAG + decoding to text" latency row without `--decoding-label` silently copied the plain run's numbers | valid | minor (finder: major) | That label now always reads the decoding run |
| G1-2 | `--sampling 0` and `-1` were treated differently by `--teacher-row` and in overlap file names | valid | minor | Both mean "the full files" everywhere |
| G1-3 | Scoring a latency folder with and without `--batch-subquery-decoding` wrote the same overlap file | valid | minor | The file name records the flag |
| G1-4 | The duplicate-run error suggested `--sampling` even when runs differ only in batch size or vLLM use | valid | minor | The message names what differs and what to do |
| G1-5 | Rebuilding the baselines filled cells the README leaves blank (batched times, Direct's search success) | valid | minor | Blank when batch size > 1, or when nothing was retrieved |
| G1-6 | The committed figures weren't redrawn after the figure script changed | partial | minor | Redrawn; only `checkpoints.png` changed visibly, the rest by a pixel or two of axis range |
| G1-7 | The Naive RAG label and the step axis assumed step-1,300 rows exist | valid | minor | Label and axis follow the data |
| G1-8 | The GPU smoke test's peak memory isn't a training-step budget (fp32 loss over every position vs a few labelled tokens in training) | partial | minor | Docstring and README say what it does and doesn't measure |
| G2-1 | The resume check missed the trainable embedding model's LoRA, dropout and tokenizer settings | valid | minor | Added to the checked settings |
| G2-2 | Step-wise Naive RAG re-encoded its first token as text, so a token that is part of a UTF-8 character could change the answer (dated back to the authors' code; the reported 0.163 matched the accuracy path) | partial | minor | The first token is fed back by id and decoded with the rest; checked equal to the accuracy path on partial-UTF-8, `<think>` and special-token cases |

Also checked in round 4 and found clean: the unused-import cleanup of the authors' files (no removed name is used anywhere), the checkpoint-loading check on the real LatentRAG and control models built from tiny local models, resume after a plain Ctrl-C with both real configs, the reference-cache build run end to end with CUDA stubbed out, and the timing test under load (15 of 15 runs passed).
