"""RUN_DIR resume: src/resume.py and CustomTrainer._load_from_checkpoint."""
import json
import os
import types

import pytest
import torch
from omegaconf import OmegaConf

import resume

CFG = {
    "model": {"model_class": "LatentRAG", "num_latent_thought_tokens": 4},
    "custom_training": {"decode_thought": True, "decode_subquery": True, "temperature": 0.03},
    "data": {"train_files": ["nq.json"], "max_seq_length": 3000, "min_seq_length": 0, "batch_size": 1,
             "data_path": "/old/place"},
    "training": {"num_train_epochs": 3, "learning_rate": 1e-4, "warmup_steps": 100, "seed": 42,
                 "logging_steps": 10},
    "retriever": {"reference_cache_path": "data/reference_cache/x"},
}


def _ckpt(run, step, files=resume.REQUIRED_CHECKPOINT_FILES, epoch=1.4, cfg=CFG):
    d = run / f"checkpoint-{step}"
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_text(json.dumps({"epoch": epoch}) if f == "trainer_state.json" else "x")
    OmegaConf.save(OmegaConf.create(cfg), d / "training_config.yaml")
    return d


class _Data:
    shuffle = True

    def __init__(self):
        self.calls = []

    def shuffle_and_rebatch(self, epoch):
        self.calls.append(epoch)


def test_resumes_from_newest_complete_checkpoint(tmp_path):
    _ckpt(tmp_path, 900)
    _ckpt(tmp_path, 1000, epoch=2.3)
    _ckpt(tmp_path, 1100, files=("trainable_state.pt", "optimizer.pt"))      # save cut off: no trainer_state
    data = _Data()
    ckpt = resume.prepare_resume(str(tmp_path), data, OmegaConf.create(CFG))
    assert os.path.basename(ckpt) == "checkpoint-1000"
    assert data.calls == [2]                                                  # epoch 2's shuffle replayed


def test_a_pruned_newer_checkpoint_stops_the_resume(tmp_path):
    _ckpt(tmp_path, 1000)
    _ckpt(tmp_path, 2500, files=("trainer_state.json", "trainable_state.pt"))  # optimizer pruned after the run
    with pytest.raises(ValueError, match="would overwrite it"):
        resume.prepare_resume(str(tmp_path), _Data(), OmegaConf.create(CFG))


def test_a_finished_run_is_not_resumed(tmp_path):
    _ckpt(tmp_path, 3700)
    OmegaConf.save(OmegaConf.create(CFG), tmp_path / "training_config.yaml")   # written after the final save
    with pytest.raises(ValueError, match="finished run"):
        resume.prepare_resume(str(tmp_path), _Data(), OmegaConf.create(CFG))


def test_fresh_start_and_refusals(tmp_path):
    assert resume.prepare_resume(None, _Data(), OmegaConf.create(CFG)) is None
    assert resume.prepare_resume(str(tmp_path / "new"), _Data(), OmegaConf.create(CFG)) is None
    _ckpt(tmp_path, 100, files=("trainer_state.json", "trainable_state.pt"))  # optimizer pruned
    with pytest.raises(ValueError, match="pruned"):
        resume.prepare_resume(str(tmp_path), _Data(), OmegaConf.create(CFG))


def test_epoch_zero_needs_no_reshuffle(tmp_path):
    data = _Data()
    resume.prepare_resume(str(_ckpt(tmp_path, 50, epoch=0.3).parent), data, OmegaConf.create(CFG))
    assert data.calls == []


def test_refuses_to_resume_another_run(tmp_path, monkeypatch):
    _ckpt(tmp_path, 100)
    ablation = OmegaConf.create(CFG)
    ablation.custom_training.decode_thought = False
    with pytest.raises(ValueError, match="custom_training.decode_thought: True -> False"):
        resume.prepare_resume(str(tmp_path), _Data(), ablation)
    monkeypatch.setenv("RESUME_ANYWAY", "1")
    assert resume.prepare_resume(str(tmp_path), _Data(), ablation) is not None
    monkeypatch.delenv("RESUME_ANYWAY")
    moved = OmegaConf.create(CFG)          # paths and logging may change; the run stays the same
    moved.data.data_path, moved.training.logging_steps = "/new/disk/place/", 50
    assert resume.config_differences(OmegaConf.create(CFG), moved) == []


@pytest.mark.parametrize("section,key,value", [
    ("data", "data_path", "/old/reasoning_steps_correct"),   # another training set
    ("data", "num_eval_samples", 512),                       # another train/validation split
    ("data", "n_bins", 50),                                  # another batch order
    ("training", "max_steps", 2500),                         # another learning-rate schedule
    ("training", "weight_decay", 0.1),
    ("retriever", "top_k", 5),
    ("retriever", "encoder_lora", {"use_lora": True, "lora_alpha": 16}),   # the trainable embedding model
    ("retriever", "dropout", 0.2),
])
def test_settings_that_change_the_run_are_caught(section, key, value):
    changed = OmegaConf.create(CFG)
    OmegaConf.update(changed, f"{section}.{key}", value, force_add=True)
    diffs = resume.config_differences(OmegaConf.create(CFG), changed)
    assert any(d.startswith(f"{section}.{'data_dir' if key == 'data_path' else key}:") for d in diffs), diffs


def test_load_from_checkpoint_checks_tensor_names(tmp_path):
    from trainer import CustomTrainer
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].weight.requires_grad_(False)
    trainable = {n: torch.full_like(p, 7.0) for n, p in model.named_parameters() if p.requires_grad}
    torch.save(trainable, tmp_path / "trainable_state.pt")
    stub = types.SimpleNamespace(model=model)
    CustomTrainer._load_from_checkpoint(stub, str(tmp_path))
    assert torch.all(model[1].weight == 7) and not torch.all(model[0].weight == 7)
    torch.save({**trainable, "extra.weight": torch.zeros(1)}, tmp_path / "trainable_state.pt")
    with pytest.raises(ValueError, match="don't belong to this model"):
        CustomTrainer._load_from_checkpoint(stub, str(tmp_path))
    torch.save({"1.weight": trainable["1.weight"]}, tmp_path / "trainable_state.pt")
    with pytest.raises(ValueError, match="missing"):
        CustomTrainer._load_from_checkpoint(stub, str(tmp_path))


def test_only_interrupted_saves_means_nothing_to_resume(tmp_path):
    _ckpt(tmp_path, 100, files=("trainable_state.pt",))       # cut off before trainer_state.json
    with pytest.raises(ValueError, match="none can be resumed"):
        resume.prepare_resume(str(tmp_path), _Data(), OmegaConf.create(CFG))
