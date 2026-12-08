"""The port's shell scripts parse, pass shellcheck, and refuse bad input before doing any work."""
import os
import shutil
import subprocess

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT_SCRIPTS = [
    "scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh",
    "scripts/training/train_sftmodel_qwen3-0.6b-base_qwen3-embedding-0.6b.sh",
    "scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh",
    "scripts/evaluation/eval_sftmodel_qwen3-0.6b-base.sh",
    "scripts/evaluation/eval_baseline_qwen3-0.6b.sh",
    "scripts/launch_retriever_server/launch_qwen3-embedding-0.6b_ivfpq.sh",
    "scripts/preprocessing/download_corpus.sh",
    "scripts/preprocessing/download_qa_data.sh",
    "env.sh",
]


@pytest.mark.parametrize("script", PORT_SCRIPTS)
def test_bash_parses(script):
    subprocess.run(["bash", "-n", os.path.join(REPO, script)], check=True)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shellcheck():
    # SC2155 (export with $(pwd)) and SC1091 (sourced files) are noise here
    subprocess.run(["shellcheck", "-S", "warning", "-e", "SC2155,SC1091"]
                   + [os.path.join(REPO, s) for s in PORT_SCRIPTS], check=True)


def _run(script, *args, env=None):
    return subprocess.run(["bash", os.path.join(REPO, script), *args], capture_output=True, text=True,
                          env={**os.environ, **(env or {})}, cwd="/")


def test_scripts_refuse_bad_input():
    r = _run("scripts/training/train_latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b.sh", env={"RUN_DIR": ""})
    assert r.returncode == 1 and "Set RUN_DIR" in r.stdout
    r = _run("scripts/evaluation/eval_latentrag_qwen3-0.6b-base.sh", "/nonexistent")
    assert r.returncode == 1 and "training_config.yaml" in r.stderr
    r = _run("scripts/evaluation/eval_baseline_qwen3-0.6b.sh", "direct", env={"LATENCY": "1"})
    assert r.returncode == 1 and "naive_rag only" in r.stderr
    r = _run("scripts/evaluation/eval_baseline_qwen3-0.6b.sh", "nonsense")
    assert r.returncode == 1 and "usage" in r.stderr
