"""Find the released embedding shards, in corpus order.

Row i of the concatenated shards is passage i of the corpus (chunk_id = corpus line),
so every reader must take exactly the same files in exactly the same order. This is the
one place that decides it: shard_index_ plus four digits, sorted by number. A stray file
such as shard_index_0003_old.npy is ignored instead of shifting every later row.
"""
import glob
import os
import re

_SHARD_RE = re.compile(r"shard_index_(\d{4})\.npy$")


def list_shard_files(folder):
    """Paths of folder/shard_index_XXXX.npy, in numeric order. Raises if there are none,
    or if the numbering has a gap (a missing shard would shift every later row)."""
    paths = [p for p in glob.glob(os.path.join(folder, "shard_index_*.npy")) if _SHARD_RE.search(p)]
    if not paths:
        raise FileNotFoundError(f"no shard_index_XXXX.npy files in {folder}")
    paths.sort(key=lambda p: int(_SHARD_RE.search(p).group(1)))
    numbers = [int(_SHARD_RE.search(p).group(1)) for p in paths]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        gaps = sorted(set(range(numbers[0], numbers[-1] + 1)) - set(numbers))
        raise FileNotFoundError(f"shards in {folder} are not numbered consecutively; missing {gaps[:5]}")
    return paths
