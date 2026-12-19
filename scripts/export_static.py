#!/usr/bin/env python3
"""Export static browser-ready assets for Name Explorer using Xenova/bge-small-en-v1.5.

Produces:
  dist/model/{model_quantized.onnx,tokenizer.json,config.json}
  dist/data/gloss_vecs.int8.bin
  dist/data/lexicon.json.gz
  dist/data/domains.bin.gz
  dist/data/bidir_graph.bin.gz
  dist/data/compass.json
  dist/data/meta.json
  dist/vendor/ort/* (optional via --bundle-ort if not already present)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Padding, Tokenizer, Truncation

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "data" / "lexicon.db"
DEFAULT_DIST = REPO_ROOT / "dist"

HF_BASE = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main"
MODEL_FILES: tuple[tuple[str, str], ...] = (
    ("onnx/model_quantized.onnx", "model_quantized.onnx"),
    ("tokenizer.json", "tokenizer.json"),
    ("config.json", "config.json"),
)

ORT_FILES: tuple[str, ...] = (
    "ort.wasm.min.mjs",
    "ort.wasm.min.js",
    "ort.wasm.bundle.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
)

POS_NAMES: tuple[str, ...] = ("noun", "adj", "verb", "adv", "phrase")
POS_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(POS_NAMES)}

_DOMAIN_NORM_RE = re.compile(r"[-_\s]+")

# Exact umbrella/meta exclusion set from src/name_explorer/engine.py
_DOMAIN_EXCLUDED = frozenset(
    {
        "en",
        "terms",
        "words",
        "english",
        "english lemmas",
        "english nouns",
        "english verbs",
        "english adjectives",
        "english adverbs",
        "english terms",
        "english multiword terms",
        "english countable nouns",
        "english uncountable nouns",
        "english entries with incorrect language header",
        "pages with entries",
        "pages with 1 entry",
        "all topics",
        "fundamental",
        "all sets",
        "business",
        "sciences",
        "natural sciences",
        "physical sciences",
        "human sciences",
        "lifestyle",
        "mathematics",
        "people",
        "society",
        "culture",
        "human",
        "time",
        "language",
        "linguistics",
        "grammar",
        "slang",
        "colloquial",
        "informal",
        "archaic",
        "obsolete",
        "dated",
        "derogatory",
        "vulgar",
        "jargon",
        "idioms",
        "proverbs",
        "abbreviations",
        "acronyms",
        "initialisms",
        "lemmas",
        "nouns",
        "verbs",
        "adjectives",
        "adverbs",
        "misc",
        "other",
        "occupations",
        "collectives",
        "emotions",
        "personality",
        "sex",
        "phonology",
        "etymology",
        "semantics",
        "syntax",
        "morphology",
        "orthography",
        "lexicography",
        "punctuation",
    }
)

# Exact leak-free in-lexicon anchor sets from src/name_explorer/engine.py
_COMPASS_SPECS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "tactile",
        "Tactile",
        (
            "material",
            "tool",
            "leather",
            "paper",
            "wood",
            "metal",
            "cloth",
            "workshop",
            "handmade",
            "instrument",
        ),
        (
            "corporate",
            "financial",
            "software",
            "digital",
            "abstract",
            "bureaucracy",
            "business",
            "management",
            "system",
            "strategy",
        ),
    ),
    (
        "oldworld",
        "Old-World",
        (
            "antique",
            "medieval",
            "traditional",
            "iron",
            "brass",
            "guild",
            "heirloom",
            "ink",
            "timber",
            "bronze",
        ),
        (
            "digital",
            "electronic",
            "internet",
            "software",
            "app",
            "crypto",
            "virtual",
            "cyber",
            "modern",
        ),
    ),
    (
        "poetic",
        "Poetic",
        (
            "river",
            "moss",
            "ember",
            "feather",
            "dusk",
            "bloom",
            "pebble",
            "reed",
            "mist",
        ),
        (
            "clinical",
            "technical",
            "industrial",
            "corporate",
            "statistical",
            "administrative",
            "legal",
        ),
    ),
    (
        "concrete",
        "Concrete",
        (
            "tool",
            "vessel",
            "blade",
            "cloth",
            "stone",
            "frame",
            "instrument",
            "artifact",
        ),
        (
            "process",
            "concept",
            "theory",
            "system",
            "practice",
            "activity",
            "condition",
            "state",
        ),
    ),
)


def _clean_category_label(cat: str) -> str:
    label = cat.strip()
    if label.lower().startswith("en:"):
        label = label[3:].strip()
    return label


def _norm_domain_key(cat: str) -> str:
    cleaned = _clean_category_label(cat).lower()
    return _DOMAIN_NORM_RE.sub(" ", cleaned).strip()


def _display_domain_name(cat: str) -> str:
    cleaned = _clean_category_label(cat)
    return _DOMAIN_NORM_RE.sub(" ", cleaned).strip()


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_model_files(model_dir: Path, force_download: bool = False) -> dict[str, Any]:
    """Download Xenova/bge-small-en-v1.5 ONNX + tokenizer + config if missing and verify inputs."""
    t0 = time.perf_counter()
    model_dir.mkdir(parents=True, exist_ok=True)
    for remote_rel, local_name in MODEL_FILES:
        dst = model_dir / local_name
        if dst.is_file() and dst.stat().st_size > 0 and not force_download:
            print(f"[model] Reusing existing {dst.name} ({dst.stat().st_size:,} B)", flush=True)
            continue
        url = f"{HF_BASE}/{remote_rel}"
        print(f"[model] Downloading {url} -> {dst}", flush=True)
        tmp = dst.with_name(dst.name + ".tmp")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "name-explorer-exporter/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1 << 20)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        print(f"[model] Downloaded {dst.name} ({dst.stat().st_size:,} B)", flush=True)

    # Verify exact ONNX model signature
    model_path = model_dir / "model_quantized.onnx"
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    inputs = [(i.name, i.type, i.shape) for i in sess.get_inputs()]
    outputs = [(o.name, o.type, o.shape) for o in sess.get_outputs()]
    input_names = [i[0] for i in inputs]
    expected_inputs = ["input_ids", "attention_mask", "token_type_ids"]
    if input_names != expected_inputs:
        raise ValueError(
            f"Unexpected ONNX input names: {input_names} (expected {expected_inputs})"
        )
    out_dim = outputs[0][2][-1]
    if out_dim != 384:
        raise ValueError(f"Unexpected ONNX output dim: {out_dim} (expected 384)")

    elapsed = time.perf_counter() - t0
    print(
        f"[model] Verified {model_path.name}: inputs={input_names}, output={outputs[0]} ({elapsed:.2f}s)",
        flush=True,
    )
    return {
        "inputs": input_names,
        "output_name": outputs[0][0],
        "dim": int(out_dim),
        "elapsed_s": elapsed,
    }


def ensure_ort_vendor(ort_dir: Path, force_fetch: bool = False) -> None:
    """Bundle onnxruntime-web WASM assets into dist/vendor/ort using a temporary scratch dir."""
    if not force_fetch and all((ort_dir / name).is_file() for name in ORT_FILES):
        print(f"[ort] Reusing existing onnxruntime-web files in {ort_dir}", flush=True)
        return

    ort_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ort-fetch-"))
    try:
        print(f"[ort] Fetching onnxruntime-web via npm pack in {tmp_dir} ...", flush=True)
        res = subprocess.run(
            ["npm", "pack", "onnxruntime-web"],
            cwd=str(tmp_dir),
            check=True,
            capture_output=True,
            text=True,
        )
        tgz_name = res.stdout.strip().splitlines()[-1].strip()
        tgz_path = tmp_dir / tgz_name
        with tarfile.open(tgz_path, "r:gz") as tf:
            for fname in ORT_FILES:
                member_name = f"package/dist/{fname}"
                member = tf.getmember(member_name)
                src = tf.extractfile(member)
                if src is None:
                    raise RuntimeError(f"Missing {member_name} in {tgz_name}")
                _atomic_write_bytes(ort_dir / fname, src.read())
        print(f"[ort] Bundled {len(ORT_FILES)} files from {tgz_name} into {ort_dir}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_lexicon_db(db_path: Path) -> dict[str, Any]:
    """Load all entries from lexicon.db in ID order and resolve integer neighbor IDs."""
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT id, word, word_lower, pos, ngrams, zipf, syllables,
                   gloss, glosses_json, domain, categories_json, neighbors_json
            FROM entries
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    n = len(rows)
    words: list[str] = []
    words_lower: list[str] = []
    pos_raw: list[str] = []
    pos_ids: list[int] = []
    ngrams: list[int] = []
    zipf: list[float] = []
    syllables: list[int] = []
    domains: list[str] = []
    categories: list[list[str]] = []
    glosses_full: list[list[str]] = []
    glosses_capped: list[list[str]] = []
    embed_texts: list[str] = []
    raw_neighbors: list[list[Any]] = []

    word_to_id: dict[str, int] = {}

    for idx, row in enumerate(rows):
        entry_id = int(row["id"])
        if entry_id != idx:
            raise ValueError(f"Non-contiguous entry id {entry_id} at row {idx}")

        word = str(row["word"]).strip()
        wl = str(row["word_lower"]).strip().lower()
        p = str(row["pos"]).strip().lower()
        if p not in POS_TO_IDX:
            raise ValueError(f"Unknown POS {p!r} at id={entry_id} ({word!r})")

        ng = int(row["ngrams"])
        z = round(float(row["zipf"]), 2)
        syl = int(row["syllables"])
        dom = str(row["domain"] or "").strip()

        g_list_raw = json.loads(row["glosses_json"]) if row["glosses_json"] else []
        g_list = [str(g).strip() for g in g_list_raw if str(g).strip()]
        fallback_g = str(row["gloss"] or "").strip()
        if not g_list and fallback_g:
            g_list = [fallback_g]

        # Clean embed text: NO (domain) pollution! Include secondary sense when primary < 110 chars.
        if g_list:
            text = f"{word}: {g_list[0]}"
            if len(g_list) > 1 and len(g_list[0]) < 110:
                sec = g_list[1][:100].strip()
                if sec:
                    text = f"{text} / {sec}"
        else:
            text = word

        capped_g = [g[:220] for g in g_list]

        cats_raw = json.loads(row["categories_json"]) if row["categories_json"] else []
        cats = [_clean_category_label(str(c)) for c in cats_raw]
        cats = [c for c in cats if c]

        nbs_raw = json.loads(row["neighbors_json"]) if row["neighbors_json"] else []

        words.append(word)
        words_lower.append(wl)
        pos_raw.append(p)
        pos_ids.append(POS_TO_IDX[p])
        ngrams.append(ng)
        zipf.append(z)
        syllables.append(syl)
        domains.append(dom)
        categories.append(cats)
        glosses_full.append(g_list)
        glosses_capped.append(capped_g)
        embed_texts.append(text)
        raw_neighbors.append(nbs_raw)
        word_to_id.setdefault(wl, idx)

    # Resolve neighbors to integer IDs 0..N-1
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for idx, nb_raw in enumerate(raw_neighbors):
        seen: set[int] = set()
        resolved: list[int] = []
        for item in nb_raw:
            target: int | None = None
            if isinstance(item, int):
                if 0 <= item < n:
                    target = item
            elif isinstance(item, str):
                s = item.strip()
                if s.isdigit():
                    val = int(s)
                    if 0 <= val < n:
                        target = val
                if target is None:
                    target = word_to_id.get(s.lower())
            if target is not None and target != idx and target not in seen:
                seen.add(target)
                resolved.append(target)
        neighbors[idx] = resolved

    elapsed = time.perf_counter() - t0
    print(f"[db] Loaded {n:,} entries from {db_path.name} in {elapsed:.2f}s", flush=True)
    return {
        "count": n,
        "words": words,
        "words_lower": words_lower,
        "word_to_id": word_to_id,
        "pos_raw": pos_raw,
        "pos": pos_ids,
        "ngrams": ngrams,
        "zipf": zipf,
        "syllables": syllables,
        "domain": domains,
        "categories": categories,
        "glosses_full": glosses_full,
        "glosses": glosses_capped,
        "neighbors": neighbors,
        "embed_texts": embed_texts,
        "elapsed_s": elapsed,
    }


# --- Parallel ONNX embedding workers ---

_WORKER_TOK: Any = None
_WORKER_SESS: Any = None
_WORKER_INPUT_NAMES: list[str] = []
_WORKER_PAD_ID: int = 0


def _init_onnx_worker(model_dir: str, intra_threads: int) -> None:
    global _WORKER_TOK, _WORKER_SESS, _WORKER_INPUT_NAMES, _WORKER_PAD_ID
    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    os.environ["MKL_NUM_THREADS"] = str(intra_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(intra_threads)

    raw_tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    _WORKER_TOK = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
    pad_id = _WORKER_TOK.token_to_id("[PAD]")
    _WORKER_PAD_ID = int(pad_id) if pad_id is not None else 0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _WORKER_SESS = ort.InferenceSession(
        os.path.join(model_dir, "model_quantized.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _WORKER_INPUT_NAMES = [i.name for i in _WORKER_SESS.get_inputs()]


def _embed_chunk(args: tuple[int, list[str], int, int]) -> tuple[int, np.ndarray]:
    chunk_idx, texts, max_length, batch_size = args
    pad = Padding(pad_id=_WORKER_PAD_ID, pad_token="[PAD]")
    trunc = Truncation(max_length=max_length)
    n = len(texts)
    out_arr = np.empty((n, 384), dtype=np.float32)

    has_ttids = "token_type_ids" in _WORKER_INPUT_NAMES

    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        enc = _WORKER_TOK.encode_batch(batch, padding=pad, truncation=trunc)
        ids = np.asarray([e.ids for e in enc], dtype=np.int64)
        mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
        feed: dict[str, np.ndarray] = {
            "input_ids": ids,
            "attention_mask": mask,
        }
        if has_ttids:
            feed["token_type_ids"] = np.asarray([e.type_ids for e in enc], dtype=np.int64)

        hidden = _WORKER_SESS.run(None, feed)[0]
        # BGE-small-en-v1.5 uses CLS pooling (token 0) + L2 normalization
        cls = np.asarray(hidden[:, 0, :], dtype=np.float32)
        norms = np.linalg.norm(cls, axis=1, keepdims=True)
        cls /= np.maximum(norms, 1e-12)
        out_arr[start : start + len(batch)] = cls

    return chunk_idx, out_arr


def embed_texts_parallel(
    texts: list[str],
    model_dir: Path,
    max_length: int = 64,
    batch_size: int = 64,
    num_workers: int = 6,
    intra_threads: int = 1,
) -> tuple[np.ndarray, float]:
    """Embed all texts using length-sorted dynamic batching across parallel ONNX workers."""
    t0 = time.perf_counter()
    n = len(texts)
    order = sorted(range(n), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    chunk_size = max(batch_size * 8, 512)
    chunks: list[tuple[int, list[str], int, int]] = []
    offsets: list[tuple[int, int]] = []
    for c_idx, start in enumerate(range(0, n, chunk_size)):
        end = min(n, start + chunk_size)
        chunks.append((c_idx, sorted_texts[start:end], max_length, batch_size))
        offsets.append((start, end))

    print(
        f"[embed] Embedding {n:,} texts with {model_dir.name}/model_quantized.onnx "
        f"(max_len={max_length}, bs={batch_size}, workers={num_workers}x{intra_threads}t, chunks={len(chunks)}) ...",
        flush=True,
    )

    sorted_vecs = np.empty((n, 384), dtype=np.float32)
    done = 0
    next_report = max(1, n // 10)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=_init_onnx_worker,
        initargs=(str(model_dir), intra_threads),
    ) as pool:
        for c_idx, vecs_chunk in pool.map(_embed_chunk, chunks):
            s, e = offsets[c_idx]
            sorted_vecs[s:e] = vecs_chunk
            done += e - s
            if done >= next_report or done == n:
                el = time.perf_counter() - t0
                rate = done / max(el, 1e-6)
                eta = (n - done) / max(rate, 1e-6)
                print(
                    f"[embed] {done:>7,}/{n:,} ({100.0 * done / n:5.1f}%) | "
                    f"{el:6.1f}s | {rate:6.1f} txt/s | ETA {eta:5.1f}s",
                    flush=True,
                )
                next_report += max(1, n // 10)

    vecs = np.empty((n, 384), dtype=np.float32)
    vecs[np.asarray(order, dtype=np.int64)] = sorted_vecs
    elapsed = time.perf_counter() - t0
    print(
        f"[embed] Completed {n:,} float32 L2-normalized embeddings in {elapsed:.2f}s "
        f"({n / max(elapsed, 1e-6):.1f} txt/s)",
        flush=True,
    )
    return vecs, elapsed


def export_gloss_vecs_int8(vecs: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Write LXV1 int8-quantized gloss vectors and verify cosine reconstruction error."""
    t0 = time.perf_counter()
    n, dim = vecs.shape
    scales = np.maximum(np.max(np.abs(vecs), axis=1), 1e-8).astype(np.float32)
    q = np.clip(np.rint((vecs / scales[:, None]) * 127.0), -127, 127).astype(np.int8)

    header = struct.pack("<4sIII", b"LXV1", n, dim, 0)
    payload = header + scales.astype("<f4").tobytes() + q.tobytes()
    _atomic_write_bytes(out_path, payload)

    # Verify max cosine reconstruction error on 1,000 random rows
    rng = np.random.default_rng(42)
    sample_size = min(1000, n)
    sample_idx = rng.choice(n, size=sample_size, replace=False)
    orig = vecs[sample_idx]
    deq = q[sample_idx].astype(np.float32) * (scales[sample_idx, None] / 127.0)
    deq_norms = np.maximum(np.linalg.norm(deq, axis=1, keepdims=True), 1e-12)
    deq_unit = deq / deq_norms

    cos_sim = np.sum(orig * deq_unit, axis=1)
    cos_err = 1.0 - cos_sim
    max_cos_err = float(np.max(cos_err))
    mean_cos_err = float(np.mean(cos_err))
    max_raw_dot_err = float(np.max(np.abs(1.0 - np.sum(orig * deq, axis=1))))

    if max_cos_err >= 0.001:
        raise RuntimeError(
            f"Int8 quantization max cosine error {max_cos_err:.6f} >= 0.001 threshold!"
        )

    elapsed = time.perf_counter() - t0
    print(
        f"[vecs] Wrote {out_path.name} ({len(payload):,} B) in {elapsed:.2f}s | "
        f"1000-row max_cos_err={max_cos_err:.6f}, mean_cos_err={mean_cos_err:.6f}, "
        f"max_raw_dot_err={max_raw_dot_err:.6f}",
        flush=True,
    )
    return {
        "bytes": len(payload),
        "raw_bytes": len(payload),
        "sample_size": sample_size,
        "max_cosine_error": round(max_cos_err, 7),
        "mean_cosine_error": round(mean_cos_err, 7),
        "max_raw_dot_error": round(max_raw_dot_err, 7),
        "elapsed_s": elapsed,
    }


def export_lexicon_json_gz(lex: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Export compact columnar lexicon JSON (gzipped)."""
    t0 = time.perf_counter()
    payload_obj = {
        "count": lex["count"],
        "pos_names": list(POS_NAMES),
        "words": lex["words"],
        "pos": lex["pos"],
        "ngrams": lex["ngrams"],
        "zipf": lex["zipf"],
        "syllables": lex["syllables"],
        "domain": lex["domain"],
        "glosses": lex["glosses"],
        "neighbors": lex["neighbors"],
    }
    raw_bytes = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    _atomic_write_bytes(out_path, gz_bytes)

    elapsed = time.perf_counter() - t0
    print(
        f"[lexicon] Wrote {out_path.name}: raw={len(raw_bytes):,} B -> gz={len(gz_bytes):,} B "
        f"in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "bytes": len(gz_bytes),
        "raw_bytes": len(raw_bytes),
        "elapsed_s": elapsed,
    }


def export_domains_bin_gz(
    lex: dict[str, Any], vecs: np.ndarray, out_path: Path
) -> dict[str, Any]:
    """Recompute clean Wiktionary domain centroids using new Xenova embeddings and export gzipped."""
    t0 = time.perf_counter()
    n, dim = vecs.shape
    buckets: dict[str, list[int]] = {}
    display_names: dict[str, str] = {}

    for idx in range(n):
        seen_for_entry: set[str] = set()
        tags = list(lex["categories"][idx])
        if lex["domain"][idx]:
            tags.append(lex["domain"][idx])
        for raw_tag in tags:
            dk = _norm_domain_key(raw_tag)
            if not dk or dk in seen_for_entry:
                continue
            seen_for_entry.add(dk)
            buckets.setdefault(dk, []).append(idx)
            if dk not in display_names:
                display_names[dk] = _display_domain_name(raw_tag)

    min_count = 2 if n < 500 else 15
    max_count = 1500

    kept: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for dk, idxs in buckets.items():
        cnt = len(idxs)
        if cnt < min_count or cnt > max_count:
            continue
        if dk in _DOMAIN_EXCLUDED or len(dk) < 2:
            continue
        arr = np.asarray(idxs, dtype=np.uint32)
        centroid = _l2_normalize_vec(vecs[arr].mean(axis=0))
        if float(np.linalg.norm(centroid)) <= 1e-12:
            continue
        kept.append((dk, display_names.get(dk, dk), arr, centroid))

    # Deterministic order: largest domains first, then alphabetical by normalized key
    kept.sort(key=lambda item: (-len(item[2]), item[0]))

    names: list[str] = []
    counts: list[int] = []
    member_offsets: list[int] = [0]
    member_chunks: list[np.ndarray] = []
    centroid_rows: list[np.ndarray] = []

    offset = 0
    for _dk, name, arr, centroid in kept:
        names.append(name)
        cnt = int(len(arr))
        counts.append(cnt)
        offset += cnt
        member_offsets.append(offset)
        member_chunks.append(arr)
        centroid_rows.append(centroid)

    member_ids = (
        np.concatenate(member_chunks).astype("<u4", copy=False)
        if member_chunks
        else np.zeros(0, dtype="<u4")
    )
    centroids_mat = (
        np.ascontiguousarray(np.vstack(centroid_rows), dtype="<f4")
        if centroid_rows
        else np.zeros((0, dim), dtype="<f4")
    )

    meta_obj = {
        "names": names,
        "counts": counts,
        "dim": dim,
        "member_offsets": member_offsets,
        "member_ids_len": int(len(member_ids)),
    }
    meta_bytes = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    meta_len = len(meta_bytes)
    pad_len = (4 - ((4 + meta_len) % 4)) % 4

    raw_bytes = (
        struct.pack("<I", meta_len)
        + meta_bytes
        + (b"\x00" * pad_len)
        + member_ids.tobytes()
        + centroids_mat.tobytes()
    )
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    _atomic_write_bytes(out_path, gz_bytes)

    elapsed = time.perf_counter() - t0
    print(
        f"[domains] Wrote {out_path.name}: {len(names):,} domains, {len(member_ids):,} memberships | "
        f"raw={len(raw_bytes):,} B -> gz={len(gz_bytes):,} B in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "domains_count": len(names),
        "member_ids_len": int(len(member_ids)),
        "bytes": len(gz_bytes),
        "raw_bytes": len(raw_bytes),
        "elapsed_s": elapsed,
    }


def export_bidir_graph_bin_gz(lex: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Build symmetrized CSR adjacency with smoothed (deg + 15)^(-0.5) edge weights (LXG1)."""
    t0 = time.perf_counter()
    n = lex["count"]
    neighbors = lex["neighbors"]

    counts = np.fromiter((len(nb) for nb in neighbors), dtype=np.int32, count=n)
    total_dir = int(counts.sum())

    if total_dir == 0:
        indptr = np.zeros(n + 1, dtype="<u4")
        indices = np.zeros(0, dtype="<u4")
        weights = np.zeros(0, dtype="<f4")
    else:
        src = np.repeat(np.arange(n, dtype=np.int32), counts)
        dst = np.fromiter(
            (v for nb in neighbors for v in nb),
            dtype=np.int32,
            count=total_dir,
        )
        all_u = np.concatenate((src, dst))
        all_v = np.concatenate((dst, src))
        n64 = np.int64(n)
        unique_keys = np.unique(all_u.astype(np.int64) * n64 + all_v.astype(np.int64))
        u = (unique_keys // n64).astype(np.int32)
        v = (unique_keys % n64).astype(np.int32)

        deg = np.bincount(u, minlength=n).astype(np.int32)
        indptr_i = np.empty(n + 1, dtype=np.uint32)
        indptr_i[0] = 0
        np.cumsum(deg, dtype=np.uint32, out=indptr_i[1:])

        inv_sqrt_deg = (deg.astype(np.float32) + 15.0) ** -0.5
        weights_f = (inv_sqrt_deg[u] * inv_sqrt_deg[v]).astype(np.float32, copy=False)

        indptr = indptr_i.astype("<u4", copy=False)
        indices = v.astype("<u4", copy=False)
        weights = weights_f.astype("<f4", copy=False)

    nnz = int(len(indices))
    header = struct.pack("<4sIII", b"LXG1", n, nnz, 0)
    raw_bytes = header + indptr.tobytes() + indices.tobytes() + weights.tobytes()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=9, mtime=0)
    _atomic_write_bytes(out_path, gz_bytes)

    elapsed = time.perf_counter() - t0
    print(
        f"[graph] Wrote {out_path.name}: N={n:,}, nnz={nnz:,} (from {total_dir:,} directed) | "
        f"raw={len(raw_bytes):,} B -> gz={len(gz_bytes):,} B in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "nnz": nnz,
        "directed_edges": total_dir,
        "bytes": len(gz_bytes),
        "raw_bytes": len(raw_bytes),
        "elapsed_s": elapsed,
    }


def export_compass_json(
    lex: dict[str, Any], vecs: np.ndarray, out_path: Path
) -> dict[str, Any]:
    """Compute the 4 leak-free anchor-averaged unit vectors rounded to 5 decimals."""
    t0 = time.perf_counter()
    dim = int(vecs.shape[1])
    word_to_id = lex["word_to_id"]
    axes: list[dict[str, Any]] = []

    for cid, label, pos_words, neg_words in _COMPASS_SPECS:
        pos_ids = [word_to_id[w] for w in pos_words if w in word_to_id]
        neg_ids = [word_to_id[w] for w in neg_words if w in word_to_id]
        if not pos_ids or not neg_ids:
            raise RuntimeError(
                f"Compass axis {cid!r} missing anchors (pos={len(pos_ids)}, neg={len(neg_ids)})"
            )
        pos_mean = vecs[pos_ids].mean(axis=0)
        neg_mean = vecs[neg_ids].mean(axis=0)
        unit = _l2_normalize_vec(pos_mean - neg_mean)
        axes.append(
            {
                "id": cid,
                "label": label,
                "vec": [round(float(x), 5) for x in unit.tolist()],
            }
        )

    payload_obj = {"dim": dim, "axes": axes}
    raw_bytes = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    _atomic_write_bytes(out_path, raw_bytes)

    elapsed = time.perf_counter() - t0
    print(
        f"[compass] Wrote {out_path.name}: {len(axes)} axes ({len(raw_bytes):,} B) in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "axes_count": len(axes),
        "bytes": len(raw_bytes),
        "raw_bytes": len(raw_bytes),
        "elapsed_s": elapsed,
    }


def run_sanity_checks(lex: dict[str, Any], vecs: np.ndarray) -> None:
    """Spot-check clean embeddings on 'quill' (secondary sense captured, no music domain pollution)."""
    w2id = lex["word_to_id"]
    if "quill" not in w2id:
        return
    qid = w2id["quill"]
    qvec = vecs[qid]
    sims = vecs @ qvec
    top_idx = np.argpartition(-sims, 12)[:12]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    top_words = [(lex["words"][i], round(float(sims[i]), 4)) for i in top_idx]
    probes = {}
    for w in ("pen", "feather", "ink", "fountain pen", "music", "cello", "porcupine"):
        if w in w2id:
            probes[w] = round(float(sims[w2id[w]]), 4)
    print(f"[sanity] quill embed text: {lex['embed_texts'][qid]!r}", flush=True)
    print(f"[sanity] quill top-12 neighbors: {top_words}", flush=True)
    print(f"[sanity] quill probe sims: {probes}", flush=True)


def export_meta_json(
    dist_dir: Path,
    lex: dict[str, Any],
    vecs_info: dict[str, Any],
    lex_info: dict[str, Any],
    dom_info: dict[str, Any],
    graph_info: dict[str, Any],
    compass_info: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Write dist/data/meta.json with cache key, stats, and exact asset byte sizes."""
    pos_counts = {p: 0 for p in POS_NAMES}
    for p, cnt in Counter(lex["pos_raw"]).items():
        pos_counts[p] = int(cnt)
    ngram_counts = {str(k): int(v) for k, v in sorted(Counter(lex["ngrams"]).items())}
    unique_entry_domains_count = len({d.lower() for d in lex["domain"] if d})

    raw_size_overrides: dict[str, int] = {
        "data/gloss_vecs.int8.bin": vecs_info["raw_bytes"],
        "data/lexicon.json.gz": lex_info["raw_bytes"],
        "data/domains.bin.gz": dom_info["raw_bytes"],
        "data/bidir_graph.bin.gz": graph_info["raw_bytes"],
        "data/compass.json": compass_info["raw_bytes"],
    }

    asset_paths: list[str] = [
        "data/gloss_vecs.int8.bin",
        "data/lexicon.json.gz",
        "data/domains.bin.gz",
        "data/bidir_graph.bin.gz",
        "data/compass.json",
        "model/model_quantized.onnx",
        "model/tokenizer.json",
        "model/config.json",
    ]
    for fname in ORT_FILES:
        rel = f"vendor/ort/{fname}"
        if (dist_dir / rel).is_file():
            asset_paths.append(rel)

    assets: dict[str, dict[str, Any]] = {}
    hasher = hashlib.sha256()
    total_asset_bytes = 0
    total_raw_bytes = 0

    for rel in asset_paths:
        fp = dist_dir / rel
        if not fp.is_file():
            continue
        sz = fp.stat().st_size
        raw_sz = raw_size_overrides.get(rel, sz)
        digest = _sha256_file(fp)
        assets[rel] = {
            "bytes": sz,
            "raw_bytes": raw_sz,
            "sha256": digest[:16],
        }
        total_asset_bytes += sz
        total_raw_bytes += raw_sz
        hasher.update(f"{rel}:{sz}:{digest}\n".encode("utf-8"))

    cache_key = f"name-explorer-v1-{hasher.hexdigest()[:12]}"

    meta = {
        "version": "v1",
        "cache_key": cache_key,
        "model": "Xenova/bge-small-en-v1.5",
        "model_file": "model/model_quantized.onnx",
        "tokenizer_file": "model/tokenizer.json",
        "pooling": "cls",
        "max_length": 64,
        "count": lex["count"],
        "dim": 384,
        "domains_count": dom_info["domains_count"],
        "unique_entry_domains_count": unique_entry_domains_count,
        "domain_memberships_count": dom_info["member_ids_len"],
        "nnz": graph_info["nnz"],
        "pos_names": list(POS_NAMES),
        "pos_counts": pos_counts,
        "ngram_counts": ngram_counts,
        "quantization": {
            "scheme": "int8_per_row_max_abs",
            "sample_size": vecs_info["sample_size"],
            "max_cosine_error": vecs_info["max_cosine_error"],
            "mean_cosine_error": vecs_info["mean_cosine_error"],
            "max_raw_dot_error": vecs_info["max_raw_dot_error"],
        },
        "assets": assets,
        "total_asset_bytes": total_asset_bytes,
        "total_raw_bytes": total_raw_bytes,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }

    raw_bytes = (json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(out_path, raw_bytes)
    print(
        f"[meta] Wrote {out_path.name} ({len(raw_bytes):,} B) | cache_key={cache_key} | "
        f"total_asset_bytes={total_asset_bytes:,} B ({total_asset_bytes / (1024 * 1024):.2f} MiB)",
        flush=True,
    )
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export static Name Explorer bundle into dist/")
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to data/lexicon.db")
    p.add_argument("--dist", type=Path, default=DEFAULT_DIST, help="Output dist/ directory")
    p.add_argument("--workers", type=int, default=6, help="Parallel ONNX worker processes")
    p.add_argument("--intra-threads", type=int, default=1, help="ORT intra_op_num_threads")
    p.add_argument("--batch-size", type=int, default=64, help="Embedding batch size")
    p.add_argument("--max-length", type=int, default=64, help="Max token length")
    p.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download Xenova/bge-small-en-v1.5 even if already present",
    )
    p.add_argument(
        "--bundle-ort",
        action="store_true",
        help="Fetch/overwrite onnxruntime-web WASM assets into dist/vendor/ort",
    )
    return p.parse_args()


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()
    dist_dir: Path = args.dist.resolve()
    model_dir = dist_dir / "model"
    data_dir = dist_dir / "data"
    ort_dir = dist_dir / "vendor" / "ort"
    data_dir.mkdir(parents=True, exist_ok=True)

    ensure_model_files(model_dir, force_download=args.force_download)
    ensure_ort_vendor(ort_dir, force_fetch=args.bundle_ort)

    lex = load_lexicon_db(args.db.resolve())
    vecs, embed_s = embed_texts_parallel(
        lex["embed_texts"],
        model_dir=model_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_workers=args.workers,
        intra_threads=args.intra_threads,
    )

    run_sanity_checks(lex, vecs)

    vecs_info = export_gloss_vecs_int8(vecs, data_dir / "gloss_vecs.int8.bin")
    lex_info = export_lexicon_json_gz(lex, data_dir / "lexicon.json.gz")
    dom_info = export_domains_bin_gz(lex, vecs, data_dir / "domains.bin.gz")
    graph_info = export_bidir_graph_bin_gz(lex, data_dir / "bidir_graph.bin.gz")
    compass_info = export_compass_json(lex, vecs, data_dir / "compass.json")

    export_meta_json(
        dist_dir=dist_dir,
        lex=lex,
        vecs_info=vecs_info,
        lex_info=lex_info,
        dom_info=dom_info,
        graph_info=graph_info,
        compass_info=compass_info,
        out_path=data_dir / "meta.json",
    )

    total_s = time.perf_counter() - t_total
    print(f"[done] Full static export completed in {total_s:.2f}s (embed={embed_s:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
