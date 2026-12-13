"""Disk-backed forward-field chunking for adjoint overlap gradients."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class MemmapConfig:
    """Configuration for memmap chunk storage."""

    directory: str
    chunk_size: int = 64
    dtype: str = "float32"


def _chunk_paths(directory, names, index):
    return {name: directory / f"chunk_{index:06d}_{name}.dat" for name in names}


class ForwardFieldChunkWriter:
    """Write forward fields to deterministic memmap chunks on disk."""

    def __init__(
        self,
        config: MemmapConfig,
        field_names: tuple[str, ...],
        field_shape: tuple[int, ...],
    ):
        self.config = config
        self.field_names = field_names
        self.field_shape = tuple(field_shape)
        self.dtype = np.dtype(config.dtype)
        self.path = Path(config.directory)
        self.path.mkdir(parents=True, exist_ok=True)

        self._buffer = []
        self._chunk_lengths: list[int] = []

    def append(self, fields: dict[str, np.ndarray]):
        """Append one forward step into the chunk buffers."""
        step = {}
        for name in self.field_names:
            arr = np.array(fields[name], dtype=self.dtype, copy=True, order="C")
            if arr.shape != self.field_shape:
                raise ValueError(
                    f"Field {name!r} shape {arr.shape} != expected {self.field_shape}"
                )
            step[name] = arr
        self._buffer.append(step)
        if len(self._buffer) >= self.config.chunk_size:
            self.flush()

    def flush(self):
        """Flush current buffers to disk as one chunk."""
        if not self._buffer:
            return
        paths = _chunk_paths(self.path, self.field_names, len(self._chunk_lengths))
        for name, path in paths.items():
            with path.open("wb") as stream:
                for step in self._buffer:
                    step[name].tofile(stream)
        self._chunk_lengths.append(len(self._buffer))
        self._buffer.clear()

    def finalize(self):
        """Flush remaining data and write metadata."""
        self.flush()
        metadata = {
            "field_names": list(self.field_names),
            "field_shape": list(self.field_shape),
            "dtype": self.dtype.str,
            "chunk_lengths": self._chunk_lengths,
            "total_steps": sum(self._chunk_lengths),
        }
        (self.path / "metadata.json").write_text(json.dumps(metadata, indent=2))


class ReverseFieldChunkReader:
    """Read forward field chunks in reverse order for adjoint accumulation."""

    def __init__(self, directory: str, delete_consumed: bool = False):
        self.path = Path(directory)
        meta_path = self.path / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing memmap metadata: {meta_path}")

        self.meta = json.loads(meta_path.read_text())
        self.field_names = tuple(self.meta["field_names"])
        self.field_shape = tuple(self.meta["field_shape"])
        self.dtype = np.dtype(self.meta["dtype"])
        self.chunk_lengths = list(self.meta["chunk_lengths"])
        self.total_steps = int(self.meta["total_steps"])
        self.delete_consumed = delete_consumed

    def _map(self, path, shape):
        """Keep live views file-backed even when Windows locks mapped files."""
        if self.delete_consumed and os.name == "nt":
            with tempfile.TemporaryFile() as backing, path.open("rb") as source:
                shutil.copyfileobj(source, backing)
                return np.memmap(backing, mode="r", dtype=self.dtype, shape=shape)
        return np.memmap(path, mode="r", dtype=self.dtype, shape=shape)

    def iter_chunks_reverse(self):
        """Yield chunk dicts {field_name: memmap} from latest to earliest."""
        for chunk_idx in reversed(range(len(self.chunk_lengths))):
            shape = (int(self.chunk_lengths[chunk_idx]), *self.field_shape)
            paths = _chunk_paths(self.path, self.field_names, chunk_idx)
            chunk = {name: self._map(path, shape) for name, path in paths.items()}
            try:
                yield chunk_idx, chunk
            finally:
                if self.delete_consumed:
                    for path in paths.values():
                        path.unlink(missing_ok=True)


def compute_overlap_gradient_memmap(
    reader: ReverseFieldChunkReader,
    adjoint_history: Iterable[np.ndarray],
    field_key: str = "Ez",
) -> np.ndarray:
    """Accumulate standard overlap gradient from memmap forward history.

    Gradient = sum_t forward[t] * adjoint[T-1-t]
    """
    adj = map(np.asarray, adjoint_history)
    first = next(adj, None)
    if first is None:
        raise ValueError("adjoint_history must not be empty")

    grad = np.zeros(reader.field_shape, dtype=np.float64)
    adjoint = islice(chain((first,), adj), reader.total_steps)
    for _chunk_id, chunk in reader.iter_chunks_reverse():
        forward = reversed(np.asarray(chunk[field_key]))
        for field, dual in zip(forward, adjoint, strict=False):
            grad += field * dual

    return grad.astype(np.float32)
