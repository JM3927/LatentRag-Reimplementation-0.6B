"""Resuming a training run from a fixed folder (RUN_DIR), shared by train.py and train_sft.py.

Rerunning a training command with the same RUN_DIR continues from the newest complete
checkpoint in it. Three things have to be right for that to equal an uninterrupted run,
and this module checks them:

1. The checkpoint is complete. A save interrupted by Ctrl-C or a crash leaves a
   checkpoint-N folder without trainer_state.json (written last); it is skipped. A
   finished checkpoint whose optimizer files were pruned stops the resume instead.
2. The run's settings haven't changed. Resuming the ablation in the main run's folder,
   or with different data, would otherwise continue silently from the wrong weights.
3. The batch order is the same. The dataset reshuffles at every epoch end with seed + epoch,
   so the resumed epoch's shuffle is replayed before training starts.
"""
import json
import logging
import os
import re

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")

# Files that make a checkpoint resumable: the HF Trainer's own state, and trainable_state.pt
# written by CustomTrainer._save. Without optimizer.pt/scheduler.pt the Trainer silently
# starts a fresh AdamW and restarts the learning-rate warmup.
REQUIRED_CHECKPOINT_FILES = ("trainer_state.json", "trainable_state.pt", "optimizer.pt", "scheduler.pt")

# Settings that must match for a resume to continue the same run: what goes into the
# model, the data and its split and order, and the optimizer and learning-rate schedule.
# Logging, saving and evaluation settings may change. A key missing on both sides compares
# equal, so adding a key here doesn't block resuming older runs.
RESUME_KEYS = {
    "model": None,              # whole section
    "custom_training": None,    # whole section (decode_thought / decode_subquery, loss weights, ...)
    "data": ["train_files", "data_dir", "max_seq_length", "min_seq_length", "batch_size", "n_bins",
             "split_train_eval_set", "num_eval_samples", "num_train_samples", "title_in_first_line",
             "filter_em_correct", "filter_cover_em_correct", "filter_llm_judge_correct"],
    "training": ["num_train_epochs", "max_steps", "learning_rate", "lr_scheduler_type", "lr_scheduler_kwargs",
                 "warmup_steps", "warmup_ratio", "weight_decay", "max_grad_norm", "optim", "adam_beta1",
                 "adam_beta2", "adam_epsilon", "gradient_accumulation_steps", "per_device_train_batch_size",
                 "seed"],
    "retriever": ["encoder_name_or_path", "custom_encoder_name_or_path", "tokenizer_name_or_path",
                  "custom_tokenizer_name_or_path", "encoder_lora", "dropout", "encoder_query_max_length",
                  "reference_cache_path", "share_encoder", "encoder_trainable", "top_k"],
}


def run_dir_from_env():
    """RUN_DIR from the environment, or None."""
    run_dir = os.getenv("RUN_DIR")
    return run_dir or None


def latest_complete_checkpoint(output_dir):
    """The highest-numbered checkpoint-N folder that has every file in
    REQUIRED_CHECKPOINT_FILES, or None. Incomplete ones are logged and skipped."""
    if not output_dir or not os.path.isdir(output_dir):
        return None
    steps = sorted(((int(m.group(1)), name) for name in os.listdir(output_dir)
                    if (m := _CKPT_RE.match(name)) and os.path.isdir(os.path.join(output_dir, name))),
                   reverse=True)
    for _, name in steps:
        path = os.path.join(output_dir, name)
        missing = [f for f in REQUIRED_CHECKPOINT_FILES if not os.path.isfile(os.path.join(path, f))]
        if not missing:
            return path
        if "trainer_state.json" in missing:   # written last: this save was cut off; the one before is fine
            logger.warning(f"Skipping {path}: the save was interrupted (no trainer_state.json)")
            continue
        # A finished checkpoint with files removed. Resuming from an older one would retrain over it.
        raise ValueError(f"{path} lacks {', '.join(missing)} (pruned?), so training can't continue from it, "
                         f"and resuming from an older checkpoint would overwrite it. Use a new RUN_DIR, or "
                         f"move the pruned checkpoints out of {output_dir}.")
    return None


def _pick(cfg, section, keys):
    sec = cfg.get(section) if cfg is not None else None
    if sec is None:
        return None
    sec = OmegaConf.to_container(sec, resolve=True) if OmegaConf.is_config(sec) else dict(sec)
    if section == "data" and sec.get("data_path"):
        # The data folder's name (e.g. reasoning_steps_subset20k vs reasoning_steps_correct), not its
        # full path, so moving the repo or the data disk doesn't block a resume.
        sec["data_dir"] = os.path.basename(os.path.normpath(str(sec["data_path"])))
    if keys is None:
        return sec
    return {k: sec.get(k) for k in keys}


def config_differences(saved, current):
    """List of 'section.key: saved -> current' strings for the settings in RESUME_KEYS."""
    diffs = []
    for section, keys in RESUME_KEYS.items():
        a, b = _pick(saved, section, keys), _pick(current, section, keys)
        if a is None and b is None:
            continue
        a, b = a or {}, b or {}
        for k in sorted(set(a) | set(b), key=str):
            if a.get(k) != b.get(k):
                diffs.append(f"{section}.{k}: {a.get(k)!r} -> {b.get(k)!r}")
    return diffs


def check_resume_config(checkpoint, current_config):
    """Raise if the checkpoint was trained with different settings (see RESUME_KEYS).
    Set RESUME_ANYWAY=1 to resume regardless."""
    path = os.path.join(checkpoint, "training_config.yaml")
    if not os.path.isfile(path):
        logger.warning(f"{path} not found; can't check that the resumed run used the same settings")
        return
    diffs = config_differences(OmegaConf.load(path), current_config)
    if not diffs:
        return
    msg = (f"{checkpoint} was trained with different settings:\n  " + "\n  ".join(diffs[:20])
           + "\nUse a new RUN_DIR for a different run, or set RESUME_ANYWAY=1 to resume anyway.")
    if os.getenv("RESUME_ANYWAY", "0") == "1":
        logger.warning(msg)
    else:
        raise ValueError(msg)


def replay_epoch_shuffle(train_dataset, checkpoint):
    """Reshuffle the dataset as the ShuffleCallback would have by the checkpoint's epoch.

    The shuffle is seeded with seed + epoch and doesn't depend on earlier shuffles, so
    replaying only the last one is enough. Returns the epoch replayed (0 = none needed).
    """
    if not (getattr(train_dataset, "shuffle", False) and hasattr(train_dataset, "shuffle_and_rebatch")):
        return 0
    with open(os.path.join(checkpoint, "trainer_state.json")) as f:
        epoch = int(json.load(f)["epoch"])
    if epoch > 0:
        train_dataset.shuffle_and_rebatch(epoch)
    return epoch


def prepare_resume(run_dir, train_dataset, config):
    """Everything train*.py does before trainer.train(): returns the checkpoint to pass
    as resume_from_checkpoint, or None for a fresh start."""
    if not run_dir:
        return None
    if os.path.isfile(os.path.join(run_dir, "training_config.yaml")) and os.getenv("RESUME_ANYWAY", "0") != "1":
        # train*.py writes this at the top of the run folder only after the final save
        raise ValueError(f"{run_dir} holds a finished run; resuming would train past it and overwrite the "
                         f"final model. Use a new RUN_DIR (RESUME_ANYWAY=1 to do it anyway).")
    checkpoint = latest_complete_checkpoint(run_dir)
    if checkpoint is None:
        if os.path.isdir(run_dir) and any(_CKPT_RE.match(n) for n in os.listdir(run_dir)):
            raise ValueError(f"{run_dir} has checkpoint folders but none can be resumed (each lacks one of "
                             f"{', '.join(REQUIRED_CHECKPOINT_FILES)}). Starting over there would overwrite "
                             f"them; use a new RUN_DIR.")
        logger.info(f"No checkpoint in {run_dir}: starting a new run there")
        return None
    check_resume_config(checkpoint, config)
    epoch = replay_epoch_shuffle(train_dataset, checkpoint)
    logger.info(f"Resuming from {checkpoint} (epoch {epoch} shuffle replayed)")
    return checkpoint
