"""CPU MiniLM inference with length-grouped batches and bounded scratch space."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from errors import AppError

log = logging.getLogger("docmind.embeddings")
_BATCH = 8


def _int8_session(model: ONNXMiniLM_L6_V2) -> Any:
    """Cache only converted model weights, outside user workspaces."""
    root = Path.home() / ".cache" / "docmind"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / f"minilm-{model._MODEL_SHA256[:16]}-int8-v1.onnx"

    def load(path: Path) -> Any:
        return model.ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    if target.is_file():
        try:
            return load(target)
        except Exception:
            log.warning("Rebuilding unreadable local INT8 model")
    from onnxruntime.quantization import (  # type: ignore[import-untyped]
        QuantType,
        quantize_dynamic,
    )

    # The converter writes intermediate files beside its input. Isolate these
    # from Chroma and concurrent instances, then publish only a loadable graph.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        source = Path(tmp) / "source.onnx"
        converted = Path(tmp) / "converted.onnx"
        shutil.copyfile(
            model.DOWNLOAD_PATH / model.EXTRACTED_FOLDER_NAME / "model.onnx", source
        )
        quantize_dynamic(
            source,
            converted,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
        session = load(converted)
        os.replace(converted, target)
        return session


class Embeddings(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LazyEmbeddings:
    """Keep Chroma's model, tokenizer, truncation and normalized mean pooling."""

    def __init__(self, fast_indexing: bool = False) -> None:
        self._fast = fast_indexing
        self._int8: Any = None
        self._init_lock = threading.Lock()
        self._model: ONNXMiniLM_L6_V2 | None = None
        # One upload batch and one interactive query may use the shared session.
        # A short question never queues behind an entire upload batch.
        self._documents = threading.Lock()
        self._queries = threading.Lock()

    def _load(self) -> ONNXMiniLM_L6_V2:
        with self._init_lock:
            if self._model is None:
                model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
                # Pinned Chroma 1.5.9 owns the archive download and checksum check.
                model._download_model_if_not_exists()
                model.tokenizer.no_padding()
                self._model = model
            return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._documents:
            return self._embed(texts, index=True)

    def embed_query(self, text: str) -> list[float]:
        with self._queries:
            return self._embed([text], index=False)[0]

    def _embed(self, texts: list[str], *, index: bool) -> list[list[float]]:
        if not texts:
            return []
        try:
            model = self._load()
            # Keep queries and small uploads in full precision. The conversion
            # cost only pays off for larger documents.
            fast = index and self._fast and len(texts) >= _BATCH
            tokens = [model.tokenizer.encode(t.replace("\n", " ")).ids for t in texts]
            order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
            result: list[list[float]] = [[] for _ in texts]
            for start in range(0, len(order), _BATCH):
                indices = order[start : start + _BATCH]
                rows = [tokens[i] for i in indices]
                if fast:
                    try:
                        if self._int8 is None:
                            self._int8 = _int8_session(model)
                        vectors = _encode(self._int8, rows)
                    except Exception as exc:
                        log.warning("INT8 unavailable (%s), using FP32", type(exc).__name__)
                        self._fast = fast = False
                        self._int8 = None
                        vectors = _encode(model.model, rows)
                else:
                    vectors = _encode(model.model, rows)
                for i, vector in zip(indices, vectors, strict=True):
                    result[i] = vector
            return result
        except Exception as exc:
            log.error("embedding failed: %s", type(exc).__name__)
            raise AppError(
                503,
                "The local embedding model is unavailable. Check the first-run "
                "download and free disk space, then retry.",
            ) from exc


def _encode(session: Any, rows: list[list[int]]) -> list[list[float]]:
    # The tokenizer still truncates at 256 tokens. Pad only to the longest
    # sequence in this sorted batch, never trim real tokens to save time.
    ids = np.zeros((len(rows), len(rows[-1])), dtype=np.int64)
    mask = np.zeros_like(ids)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
        mask[i, : len(row)] = 1
    hidden = session.run(
        None,
        {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
    )[0]
    # Reduce over real tokens only. Dividing by token count cancels in L2
    # normalization. Avoid expanding the mask into a full float64 tensor.
    pooled = np.einsum("btd,bt->bd", hidden, mask, dtype=np.float64)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid embedding")
    vectors: list[list[float]] = (pooled / norms).astype(np.float32).tolist()
    return vectors
