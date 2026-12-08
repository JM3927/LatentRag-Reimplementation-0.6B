#!/bin/bash
# Qwen3-0.6B port: Direct and Naive RAG baselines (Qwen/Qwen3-0.6B, thinking off).
# Adapted from eval_few_shot_rag_qwen2.5-7b-it_qwen3-embedding-0.6b.sh (no slurm / GLOBAL_DATA_PATH logic).
#
# Usage (from anywhere):
#   bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh direct [extra Hydra overrides]
#   bash scripts/evaluation/eval_baseline_qwen3-0.6b.sh naive_rag [extra Hydra overrides]
# e.g. ... naive_rag ++data.sampling=200
#
# Naive RAG retrieves the top 3 passages for the question once, in text mode, so the
# retrieval server must run with its query encoder (ivfpq.load_encoder=true, the default).
# Results go to data/runs/baselines/<config>/evaluation_output/ (existing files are skipped).
# LATENCY=1 (naive_rag only): step-wise latency into evaluation_with_step_wise_time_output/.
# Env: RETRIEVER_URL (default http://127.0.0.1:8001), EVAL_FILES (Python-style list).
set -e
cd "$(dirname "$0")/../.."
PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)/src"; export PYTHONPATH
export WANDB_MODE="${WANDB_MODE:-offline}"
export USE_WANDB="${USE_WANDB:-false}"  # evaluate.py otherwise calls the online wandb API on import

case "$1" in
  direct)
    if [ "${LATENCY:-0}" = 1 ]; then
      echo "LATENCY=1 works for naive_rag only: the step-wise script has no Direct model" >&2; exit 1
    fi
    MODEL_CONFIG="direct_infer_qwen3-0.6b"
    GPU_ENV="direct_infer_qwen3-0.6b/gpu_1_8g"
    RETRIEVER_ARGS=(retriever=none) ;;
  naive_rag)
    MODEL_CONFIG="few_shot_rag_qwen3-0.6b"
    GPU_ENV="few_shot_rag_qwen3-0.6b_qwen3-embedding-0.6b/gpu_1_8g"
    RETRIEVER_ARGS=(retriever=qwen3-embedding-0.6b retriever.top_k=3
                    "retriever.corpus_path='$(pwd)/data/corpus'"
                    "++retriever.base_url='${RETRIEVER_URL:-http://127.0.0.1:8001}'") ;;
  *)
    echo "usage: $0 direct|naive_rag [overrides]" >&2; exit 1 ;;
esac
shift

EVAL_FILES="${EVAL_FILES:-['nq/test.jsonl', 'triviaqa/test.jsonl', 'popqa/test.jsonl', 'hotpotqa/dev.jsonl', '2wikimultihopqa/dev.jsonl', 'musique/dev.jsonl', 'bamboogle/test.jsonl']}"

# LATENCY=1: step-wise latency benchmark (src/evaluate_with_step_wise_time.py, one question at a
# time, per-stage times) into a separate *_with_step_wise_time_output folder
EVAL_PY="src/evaluate.py"; OUT="evaluation_output"
if [ "${LATENCY:-0}" = 1 ]; then EVAL_PY="src/evaluate_with_step_wise_time.py"; OUT="evaluation_with_step_wise_time_output"; fi

python "$EVAL_PY" \
  --config-path "$(pwd)/config" \
  --config-name "$MODEL_CONFIG" \
  hydra.run.dir=. hydra.output_subdir=null \
  "++data.data_path='$(pwd)/data/qa_data'" \
  "++data.eval_files=$EVAL_FILES" \
  "++data.save_path='$(pwd)/data/runs/baselines/$MODEL_CONFIG/$OUT'" \
  gpu_env="$GPU_ENV" \
  "${RETRIEVER_ARGS[@]}" \
  training.overwrite_output_dir=false \
  "$@"
