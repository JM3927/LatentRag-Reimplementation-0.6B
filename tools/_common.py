"""Shared bits for the scripts in tools/.

Every tool runs from any folder: default paths are resolved against the repo root, and
src/ is put on sys.path so the tools can import the training and retrieval code.
Paths you pass on the command line are used as given (relative to where you are).
"""
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
CONFIG_DIR = os.path.join(REPO_ROOT, "config")
DATA_DIR = os.path.join(REPO_ROOT, "data")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def data_path(*parts):
    """A path under the repo's data/ folder (the default for every tool)."""
    return os.path.join(DATA_DIR, *parts)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def enter_repo_root():
    """chdir to the repo root. The Hydra configs hold repo-relative paths (data/..., and a
    ./config/gpu_env search path), so tools that compose them call this after making their
    own path arguments absolute."""
    os.chdir(REPO_ROOT)
