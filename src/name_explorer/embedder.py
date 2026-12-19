"""ONNX Runtime query embedder for BGE-small-en-v1.5 (CLS pooling + L2 norm)."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import onnxruntime as ort
import tokenizers
from tokenizers import Tokenizer

DEFAULT_MODEL_DIR = Path(
    "/home/dev/.cache/huggingface/hub/"
    "models--qdrant--bge-small-en-v1.5-onnx-q/"
    "snapshots/52398278842ec682c6f32300af41344b1c0b0bb2"
)


class Embedder(Protocol):
    """Minimal embedding interface implemented by OnnxEmbedder and test fakes."""

    def embed(self, texts: list[str], max_length: int = 64) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""
        ...


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    """Resolve ONNX model directory from explicit argument, env var, or default cache."""
    if model_dir is not None:
        return Path(model_dir)
    env_dir = os.environ.get("NAME_EXPLORER_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_MODEL_DIR


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vecs / norms).astype(np.float32, copy=False)


class OnnxEmbedder:
    """CPU ONNX embedder for BGE-small-en-v1.5 with CLS pooling and LRU caching."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        cache_size: int = 2048,
    ) -> None:
        self.model_dir = resolve_model_dir(model_dir)
        self.cache_size = max(0, int(cache_size))

        model_path = self.model_dir / "model_optimized.onnx"
        if not model_path.exists():
            fallback = self.model_dir / "model.onnx"
            if fallback.exists():
                model_path = fallback
            else:
                raise FileNotFoundError(
                    f"ONNX model not found in {self.model_dir} "
                    "(expected model_optimized.onnx or model.onnx)"
                )

        tokenizer_path = self.model_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {self.model_dir}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]

        out_shape = self._session.get_outputs()[0].shape
        self.dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else 384

        raw_tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if hasattr(raw_tokenizer, "compile"):
            self._tokenizer = raw_tokenizer.compile()
            self._tokenizers_v1 = True
        else:
            self._tokenizer = raw_tokenizer
            self._tokenizers_v1 = False

        pad_id = self._tokenizer.token_to_id("[PAD]")
        self._pad_id = int(pad_id) if pad_id is not None else 0

        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()

    @property
    def input_names(self) -> list[str]:
        return list(self._input_names)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _encode_batch(self, texts: Sequence[str], max_length: int) -> np.ndarray:
        if self._tokenizers_v1:
            encodings = self._tokenizer.encode_batch(
                list(texts),
                padding=tokenizers.Padding(pad_id=self._pad_id, pad_token="[PAD]"),
                truncation=tokenizers.Truncation(max_length=max_length),
            )
        else:
            with self._lock:
                self._tokenizer.enable_truncation(max_length=max_length)
                self._tokenizer.enable_padding(pad_id=self._pad_id, pad_token="[PAD]")
                encodings = self._tokenizer.encode_batch(list(texts))

        input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)

        feed: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            type_ids = np.asarray([enc.type_ids for enc in encodings], dtype=np.int64)
            feed["token_type_ids"] = type_ids

        outputs = self._session.run(self._output_names, feed)
        token_embeddings = np.asarray(outputs[0], dtype=np.float32)
        if token_embeddings.ndim == 3:
            cls_vecs = token_embeddings[:, 0, :]
        else:
            cls_vecs = token_embeddings
        return _l2_normalize(cls_vecs)

    def embed(self, texts: list[str], max_length: int = 64) -> np.ndarray:
        """Embed a list of strings with CLS pooling and L2 normalization."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        max_len = max(4, int(max_length))
        results: list[np.ndarray | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_key_to_pos: dict[tuple[str, int], list[int]] = {}

        if self.cache_size > 0:
            with self._lock:
                for idx, text in enumerate(texts):
                    key = (text, max_len)
                    cached = self._cache.get(key)
                    if cached is not None:
                        self._cache.move_to_end(key)
                        results[idx] = cached
                    else:
                        if key not in missing_key_to_pos:
                            missing_key_to_pos[key] = []
                            missing_texts.append(text)
                        missing_key_to_pos[key].append(idx)
        else:
            missing_texts = list(texts)
            for idx, text in enumerate(texts):
                missing_key_to_pos.setdefault((text, max_len), []).append(idx)

        if missing_texts:
            computed = self._encode_batch(missing_texts, max_len)
            with self._lock:
                for text, vec in zip(missing_texts, computed):
                    key = (text, max_len)
                    for pos in missing_key_to_pos[key]:
                        results[pos] = vec
                    if self.cache_size > 0:
                        self._cache[key] = vec
                        self._cache.move_to_end(key)
                        while len(self._cache) > self.cache_size:
                            self._cache.popitem(last=False)

        stacked = np.vstack([vec for vec in results if vec is not None]).astype(
            np.float32, copy=False
        )
        return stacked
