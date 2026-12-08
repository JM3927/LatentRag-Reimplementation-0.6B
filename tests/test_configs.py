"""The port's Hydra configs compose with the overrides its scripts pass, and hold the
settings the README reports."""
import os

import pytest
from hydra import compose, initialize_config_dir

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO, "config")


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    monkeypatch.chdir(REPO)   # the configs' gpu_env search path is relative to the repo root


def _compose(name, overrides=()):
    with initialize_config_dir(config_dir=CONFIG, version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def test_latentrag_training_config_matches_the_readme():
    cfg = _compose("latentrag_qwen3-0.6b-base", [
        "retriever=qwen3-embedding-0.6b", "gpu_env=latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b/gpu_1_8g",
        "+data.train_files=[a]", "+data.eval_files=null"])
    t = cfg.training
    assert cfg.model.model_name_or_path == "Qwen/Qwen3-0.6B-Base"
    assert (cfg.model.num_latent_thought_tokens, cfg.model.num_latent_subquery_tokens) == (4, 16)
    assert (t.num_train_epochs, t.warmup_steps, t.save_steps) == (3, 100, 100)
    assert (t.learning_rate, t.per_device_train_batch_size, t.gradient_accumulation_steps) == (1e-4, 1, 16)
    assert cfg.custom_training.temperature == 0.03
    assert cfg.custom_training.decode_thought and cfg.custom_training.decode_subquery
    assert cfg.retriever.reference_cache_path == "data/reference_cache/subset20k_qwen3-embedding-0.6b"
    assert cfg.data.max_seq_length == 3000
    assert not cfg.vllm.use_vllm


def test_control_and_baseline_configs():
    ctrl = _compose("sftmodel_qwen3-0.6b-base", [
        "retriever=qwen3-embedding-0.6b", "gpu_env=sftmodel_qwen3-0.6b-base_qwen3-embedding-0.6b/gpu_1_8g"])
    assert ctrl.model.model_name_or_path == "Qwen/Qwen3-0.6B-Base" and ctrl.training.num_train_epochs == 3
    assert ctrl.data.max_seq_length == 3000
    for name, gpu_env, retriever in [
            ("direct_infer_qwen3-0.6b", "direct_infer_qwen3-0.6b/gpu_1_8g", "none"),
            ("few_shot_rag_qwen3-0.6b", "few_shot_rag_qwen3-0.6b_qwen3-embedding-0.6b/gpu_1_8g",
             "qwen3-embedding-0.6b")]:
        cfg = _compose(name, [f"gpu_env={gpu_env}", f"retriever={retriever}"])
        assert cfg.model.model_name_or_path == "Qwen/Qwen3-0.6B"
        assert cfg.model.enable_thinking is False


def test_retriever_server_config():
    cfg = _compose("retriever_server_ivfpq")
    assert (cfg.ivfpq.nprobe, cfg.ivfpq.rerank_candidates) == (2048, 300)
    assert cfg.server.port == 8001
    assert cfg.ivfpq.index_path.endswith("wiki18_ivf16384_pq128.index")
