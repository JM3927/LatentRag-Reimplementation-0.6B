#!/bin/bash
# Qwen3-0.6B port: evaluate an explicit-control (SFTModel) run or checkpoint folder against the IVF-PQ server.
# Adapted from evaluation_with_step_wise_time/eval_sftmodel_qwen2.5-3b-base_qwen3-embedding-0.6b_Search-R1_qwen2.5-3b.sh.
#
# Usage (from anywhere; start the retrieval server first):
#   bash scripts/evaluation/eval_sftmodel_qwen3-0.6b-base.sh RUN_OR_CHECKPOINT_DIR [extra Hydra overrides]
# e.g.
#   bash scripts/evaluation/eval_sftmodel_qwen3-0.6b-base.sh data/runs/control/checkpoint-1300 ++data.sampling=200
#
# The control writes its subqueries as text, so the server must keep its query encoder (the default).
# Results go to RUN_OR_CHECKPOINT_DIR/evaluation_output/ (one JSON per eval file; existing files are skipped).
# Env: RETRIEVER_URL (default http://127.0.0.1:8001), EVAL_FILES (Python-style list).
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
export WANDB_MODE="${WANDB_MODE:-offline}"
export USE_WANDB="${USE_WANDB:-false}"  # evaluate.py otherwise calls the online wandb API on import

if [ -z "$1" ] || [ ! -f "$1/training_config.yaml" ]; then
  echo "usage: $0 RUN_OR_CHECKPOINT_DIR [overrides]  (the folder must contain training_config.yaml)" >&2
  exit 1
fi
LORA_PATH="$(realpath "$1")"; shift

EVAL_FILES="${EVAL_FILES:-['nq/test.jsonl', 'triviaqa/test.jsonl', 'popqa/test.jsonl', 'hotpotqa/dev.jsonl', '2wikimultihopqa/dev.jsonl', 'musique/dev.jsonl', 'bamboogle/test.jsonl']}"
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8001}"
python src/evaluate.py \
  --config-path "$LORA_PATH" \
  --config-name training_config \
  hydra.run.dir=. hydra.output_subdir=null \
  "data.data_path='$(pwd)/data/qa_data'" \
  "++data.eval_files=$EVAL_FILES" \
  "++data.save_path='$LORA_PATH/evaluation_output'" \
  "model.lora.lora_name_or_path='$LORA_PATH'" \
  "retriever.corpus_path='$(pwd)/data/corpus'" \
  data.batch_size=1 \
  vllm.use_vllm=false \
  training.overwrite_output_dir=false \
  "++retriever.base_url='$RETRIEVER_URL'" \
  "$@"
