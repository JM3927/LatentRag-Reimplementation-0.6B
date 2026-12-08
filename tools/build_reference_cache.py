"""Build the reference-embedding cache that lets LatentRAG train on an 8 GB GPU.

Training normally keeps a frozen copy of Qwen3-Embedding-0.6B on the GPU only to turn
subqueries and passages into target vectors for the alignment loss. This script computes
those targets once, so training can leave that model (~1.2 GB plus activations) out:

  1. passages:   copied from the released index shards (row = chunk_id; the same frozen
                 encoder, fp32 compute, fp16 storage). CPU only.
  2. subqueries: encoded with the exact encoder train.py would build (bf16, GPU).
  3. check:      re-encodes a sample of passages with that encoder and compares them with
                 the shard rows. The build fails if they don't match (mean cosine < 0.99).

Run with nothing else on the GPU (about 2.5 minutes):
    python tools/build_reference_cache.py
Output: data/reference_cache/subset20k_qwen3-embedding-0.6b/ (~1 GB). Training reads it
through src/reference_cache.py when retriever.reference_cache_path points at it.
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np

from _common import CONFIG_DIR, data_path, enter_repo_root, log
from retriever.shards import list_shard_files

# Inputs the model substitutes when a trajectory has no subquery (src/model/latentrag.py).
DUMMY_SUBQUERY = "dummy subquery"
DUMMY_CHUNK_IDS = [f"dummy_pos_chunk_id_{i}" for i in range(32)] + [f"dummy_neg_chunk_id_{i}" for i in range(32)]
DUMMY_CHUNK_TEXTS = [f"dummy pos chunk text {i}" for i in range(32)] + [f"dummy neg chunk text {i}" for i in range(32)]
MIN_MEAN_COSINE = 0.99


def collect(src):
    """Unique subqueries and passage ids in the training files, plus (id, text) pairs for the check.
    Subqueries get the same processing as dataset.py: None dropped, whitespace stripped."""
    files = sorted(glob.glob(os.path.join(src, "*", "train", "*.json")))
    if not files:
        sys.exit(f"No training files under {src}/*/train/")
    subqueries, chunk_ids, sample_pool = set(), set(), []
    for f in files:
        with open(f) as fh:
            results = json.load(fh)["results"]
        for x in results:
            subqueries.update(s.strip() for s in x["subqueries"] if s is not None)
            for group in x["chunk_items"] + x["hard_neg_chunk_items"]:
                for c in group:
                    chunk_ids.add(int(c["chunk_id"]))
                    if c.get("text"):
                        sample_pool.append((int(c["chunk_id"]), c["text"]))
        log(f"read {f}")
    return files, sorted(subqueries), np.array(sorted(chunk_ids), dtype=np.int64), sample_pool


def copy_passages(ids, shard_folder, out):
    """Copy the shard rows for `ids` (sorted) into out/passage_emb.npy and out/passage_ids.npy.
    Returns the passage matrix (memory-mapped) and the embedding dimension."""
    shards = [np.load(f, mmap_mode="r") for f in list_shard_files(shard_folder)]
    offsets = np.cumsum([0] + [s.shape[0] for s in shards])
    dim = shards[0].shape[1]
    if len(ids) and ids[-1] >= offsets[-1]:
        sys.exit(f"chunk id {ids[-1]} is beyond the index ({offsets[-1]:,} rows)")
    os.makedirs(out, exist_ok=True)
    emb_path = os.path.join(out, "passage_emb.npy")
    passage_emb = np.lib.format.open_memmap(emb_path + ".tmp.npy", mode="w+", dtype=np.float16,
                                            shape=(len(ids), dim))
    shard_of = np.searchsorted(offsets, ids, side="right") - 1
    for i in np.unique(shard_of):
        sel = np.nonzero(shard_of == i)[0]          # ids are sorted, so rows come out in order
        passage_emb[sel] = shards[i][ids[sel] - offsets[i]]
        if i % 20 == 0:
            log(f"  passages: shard {i + 1}/{len(shards)}")
    passage_emb.flush()
    del passage_emb
    os.replace(emb_path + ".tmp.npy", emb_path)
    np.save(os.path.join(out, "passage_ids.npy"), ids)
    log(f"wrote {len(ids):,} passage vectors ({os.path.getsize(emb_path) / 1e9:.2f} GB)")
    return np.load(emb_path, mmap_mode="r"), int(dim)


def compare(fresh, cached, sub_emb, temperature, group=18):
    """How far the cached passage vectors are from freshly encoded ones.

    Cosine between each pair is the main test. The KL / top-1 numbers score random
    subqueries against groups of 18 sampled passages at the training temperature; the
    passages are not each subquery's own positives and hard negatives, so they are a
    rough guide to how much the targets move, not a measurement on real training groups.
    """
    import torch
    cos = torch.nn.functional.cosine_similarity(fresh, cached, dim=-1)
    out = {
        "passages_checked": len(fresh),
        "cosine_mean": round(cos.mean().item(), 5),
        "cosine_p01": round(cos.quantile(0.01).item(), 5),
        "cosine_min": round(cos.min().item(), 5),
        "below_0.98": int((cos < 0.98).sum()),
    }
    n_groups = len(fresh) // group
    if n_groups and len(sub_emb) > 1:
        dim = fresh.shape[1]
        g = torch.Generator().manual_seed(0)
        q = torch.nn.functional.normalize(sub_emb[torch.randint(len(sub_emb) - 1, (n_groups,), generator=g)], dim=-1)
        n = n_groups * group
        pf = torch.nn.functional.normalize(fresh[:n], dim=-1).view(-1, group, dim)
        pc = torch.nn.functional.normalize(cached[:n], dim=-1).view(-1, group, dim)
        lf = torch.einsum("bd,bkd->bk", q, pf) / temperature
        lc = torch.einsum("bd,bkd->bk", q, pc) / temperature
        kl = torch.sum(torch.softmax(lf, -1) * (torch.log_softmax(lf, -1) - torch.log_softmax(lc, -1)), -1)
        out.update({"teacher_kl_mean": round(kl.mean().item(), 5),
                    "teacher_top1_agree": round((lf.argmax(-1) == lc.argmax(-1)).float().mean().item(), 4)})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", default=data_path("reasoning_steps_subset20k"),
                   help="folder of training trajectory files (*/train/*.json)")
    p.add_argument("--shards", default=data_path("corpus", "wiki18_100w_qwen3-embedding-0.6b_fp16_shard"))
    p.add_argument("--out", default=data_path("reference_cache", "subset20k_qwen3-embedding-0.6b"))
    p.add_argument("--config-name", default="latentrag_qwen3-0.6b-base")
    p.add_argument("--retriever", default="qwen3-embedding-0.6b")
    p.add_argument("--gpu-env", default="latentrag_qwen3-0.6b-base_qwen3-embedding-0.6b/gpu_1_8g")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--verify", type=int, default=2000, help="passages to re-encode for the check (0 = skip)")
    p.add_argument("--force", action="store_true", help="keep the cache even if the check fails")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for k in ("src", "shards", "out"):
        setattr(args, k, os.path.abspath(getattr(args, k)))
    enter_repo_root()   # the config's gpu_env search path is relative to the repo root

    # 1. collect and 2. passages (CPU)
    files, subqueries, ids, sample_pool = collect(args.src)
    log(f"{len(subqueries):,} unique subqueries, {len(ids):,} unique passages")
    passage_emb, dim = copy_passages(ids, args.shards, args.out)

    # 3. subqueries (GPU)
    import torch
    from hydra import compose, initialize_config_dir
    from retriever.encoder import Encoder

    if not torch.cuda.is_available():
        sys.exit("The encoder needs the GPU (encoder.py sends inputs to cuda)")
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=args.config_name,
                      overrides=[f"retriever={args.retriever}", f"gpu_env={args.gpu_env}"])
    encoder = Encoder.build(cfg, trainable=False, use_lora=False)   # what train.py builds as the reference
    encoder.base_model.to("cuda")
    encoder.eval()
    log(f"reference encoder: {cfg.retriever.encoder_name_or_path}, {next(encoder.parameters()).dtype}, "
        f"attn {cfg.retriever.attn_implementation}, max_length {cfg.retriever.encoder_query_max_length}")

    def encode(texts, is_query):
        out = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
        for b in range(0, len(texts), args.batch_size):
            batch = [texts[i] for i in order[b:b + args.batch_size]]
            with torch.no_grad():
                e = encoder.single_batch_encode(batch, is_query=is_query, return_tensors=True)
            out.append(e.float().cpu())
        emb = torch.cat(out) if out else torch.empty(0, dim)
        result = torch.empty_like(emb)
        result[torch.tensor(order, dtype=torch.long)] = emb
        return result

    if DUMMY_SUBQUERY not in subqueries:
        subqueries.append(DUMMY_SUBQUERY)
    t0 = time.time()
    sub_emb = encode(subqueries, is_query=True)
    np.save(os.path.join(args.out, "subquery_emb.npy"), sub_emb.numpy().astype(np.float32))
    with open(os.path.join(args.out, "subqueries.json"), "w") as f:
        json.dump(subqueries, f)
    log(f"encoded {len(subqueries):,} subqueries in {time.time() - t0:.0f} s")

    dummy_emb = encode(DUMMY_CHUNK_TEXTS, is_query=False)
    torch.save({k: dummy_emb[i].clone() for i, k in enumerate(DUMMY_CHUNK_IDS)},
               os.path.join(args.out, "extra_passages.pt"))

    # 4. check
    check = {}
    if args.verify:
        rng = random.Random(args.seed)
        sample = rng.sample(sample_pool, min(args.verify, len(sample_pool)))
        fresh = encode([t for _, t in sample], is_query=False)
        cached = torch.from_numpy(np.asarray(passage_emb[np.searchsorted(ids, [c for c, _ in sample])],
                                             dtype=np.float32))
        check = compare(fresh, cached, sub_emb, float(cfg.custom_training.temperature))
        log(f"check: {check}")

    meta = {
        "source_files": files,
        "shards": args.shards,
        "num_passages": int(len(ids)),
        "num_subqueries": len(subqueries),
        "dim": int(dim),
        "encoder": cfg.retriever.encoder_name_or_path,
        "encoder_dtype": str(next(encoder.parameters()).dtype),
        "encoder_max_length": int(cfg.retriever.encoder_query_max_length),
        "check": check,
        "forced": bool(args.force),
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if check and check["cosine_mean"] < MIN_MEAN_COSINE and not args.force:
        # meta.json is still written so the numbers can be inspected; the cache loader
        # refuses a folder whose check failed.
        sys.exit(f"Check failed: mean cosine {check['cosine_mean']} < {MIN_MEAN_COSINE}. The shard rows don't "
                 f"match the reference encoder; don't train on this cache (--force to keep it anyway).")
    log(f"done: {args.out}")


if __name__ == "__main__":
    main()
