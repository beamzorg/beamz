"""Lazy macOS bridge. Build once per process, with no files in the package."""

import ctypes as ct
import os
import subprocess
import sys
import tempfile
import weakref
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .schedule import Dispatch, fused_schedule, schedule

_fused_plan = lru_cache(maxsize=8)(fused_schedule)

HERE = Path(__file__).parent
P = ct.c_void_p
U = ct.c_uint32
Shape = tuple[int, ...]


@lru_cache(maxsize=1)
def driver() -> ct.CDLL:
    """Load the native Metal bridge lazily on macOS."""
    if sys.platform != "darwin":
        raise RuntimeError("backend='metal' requires macOS and a Metal GPU")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "beamz.dylib"
        result = subprocess.run(
            [
                "/usr/bin/clang",
                "-O3",
                "-fobjc-arc",
                "-dynamiclib",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                str(HERE / "driver.m"),
                "-o",
                str(path),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                f"Metal requires Xcode Command Line Tools: {result.stderr}"
            )
        lib = ct.CDLL(str(path))
    lib.bz_working_set.restype = ct.c_uint64
    lib.bz_compile.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.bz_compile.restype = P
    lib.bz_release.argtypes = [P]
    lib.bz_release.restype = None
    lib.bz_alloc.argtypes = [P, ct.c_size_t, ct.POINTER(P)]
    lib.bz_alloc.restype = P
    lib.bz_replay.argtypes = [P, ct.c_size_t]
    lib.bz_replay.restype = P
    lib.bz_recycle.argtypes = [P]
    lib.bz_recycle.restype = None
    lib.bz_run.argtypes = [P, ct.POINTER(P), U, P, U, U, U, U, ct.c_char_p]
    lib.bz_run.restype = ct.c_int
    return lib


@lru_cache(maxsize=8)
def compile_pipeline(defines: str) -> ct.c_void_p:
    """Cache the shader specialized for this grid and material layout."""
    source = defines + (HERE / "yee.metal").read_text()
    error = ct.create_string_buffer(4096)
    lib = driver()
    handle = P(lib.bz_compile(source.encode(), error))
    if not handle:
        raise RuntimeError(error.value.decode())
    weakref.finalize(handle, lib.bz_release, handle.value)
    return handle


class Session:
    """Own Metal buffers and commands for one execution horizon."""

    def __init__(self, defines: str, shape: Shape) -> None:
        self.shape = shape
        nz, ny, nx = shape
        # Two adjacent sites share loads and barriers on wider grids. For
        # small guides more independent groups are faster on the M4.
        self.sites_x = 2 if nx * ny >= 12_288 and nz >= 96 else 1
        self.pipeline = compile_pipeline(f"#define SITES_X {self.sites_x}\n" + defines)
        self.buffers = []
        self.storage = []
        self.ops: list[Dispatch] = []
        self.error = ct.create_string_buffer(4096)

    def allocate(self, shape: Shape, dtype: npt.DTypeLike = np.float32) -> np.ndarray:
        """Bind the next shared buffer and return a NumPy view."""
        size = max(16, int(np.prod(shape)) * np.dtype(dtype).itemsize)
        ptr = P()
        handle = driver().bz_alloc(self.pipeline, size, ct.byref(ptr))
        if not handle or ptr.value is None:
            raise MemoryError(f"Cannot allocate {size} bytes for a Metal buffer")
        self.buffers.append(handle)
        storage = (ct.c_byte * size).from_address(ptr.value)
        self.storage.append(storage)
        weakref.finalize(storage, driver().bz_release, handle)
        return np.ndarray(shape, dtype, buffer=memoryview(storage))

    def allocate_replay(self, shape: Shape) -> None:
        """Lease GPU-only scratch until all synchronous replay and reverse calls finish."""
        size = int(np.prod(shape)) * 4
        handle = driver().bz_replay(self.pipeline, size)
        if not handle:
            raise MemoryError(f"Cannot allocate {size} bytes for the Metal replay tape")
        self.buffers.append(handle)
        weakref.finalize(self, driver().bz_recycle, handle)

    def upload(
        self, data: npt.ArrayLike, dtype: npt.DTypeLike | None = None
    ) -> np.ndarray:
        """Bind a buffer initialized from host data."""
        data = np.ascontiguousarray(data, dtype)
        array = self.allocate(data.shape, data.dtype)
        array[...] = data
        return array

    def prepare(
        self,
        sites: list[Shape],
        pre_e: bool,
        launch: tuple[Shape, ...] = (),
        *,
        bounded=False,
    ) -> None:
        """Expand one Yee step into a reusable sequence of dispatches."""
        shape = self.shape
        mode = os.environ.get("BEAMZ_METAL_SCHEDULE", "auto")
        if mode not in ("auto", "split", "fused", "dense"):
            raise ValueError("BEAMZ_METAL_SCHEDULE must be auto, split, fused or dense")
        nz, ny, nx = shape
        area = nx * ny
        use_fused = mode in ("dense", "fused") or (
            mode == "auto" and area * nz >= 175_000
        )
        if use_fused and not pre_e:
            tile = (8, 12, 8) if self.sites_x == 2 else (16, 8, 4)
            # Smaller tiles cover fewer inactive lanes along a moving wavefront.
            if bounded:
                tile = (8, 8, 8) if self.sites_x == 2 else (8, 12, 4)
            self.depth, self.commands, tiles = _fused_plan(
                tuple(self.ops),
                shape,
                tuple(sites),
                depth=8 * self.sites_x,
                group=tile,
                sites_x=self.sites_x,
                launch=() if mode == "dense" else launch,
            )
            # The reverse pass remaps pipeline IDs in place.
            self.commands = self.commands.copy()
            self.tiles = self.upload(tiles)
        else:
            self.tiles = None
            planes = {site[0] for site in sites}
            self.depth, self.commands = schedule(self.ops, shape, planes, pre_e)
            # Convert plane offsets to the same linear addresses as the I/O box.
            self.commands[self.commands[:, 0] < 2, 7] *= area

    def run(self, first: int, steps: int) -> None:
        """Submit complete or partial blocks and wait for device completion."""
        buffers = (P * len(self.buffers))(*self.buffers)
        ops = self.commands
        if driver().bz_run(
            self.pipeline,
            buffers,
            len(buffers),
            ops.ctypes.data,
            len(ops),
            self.depth,
            first,
            steps,
            self.error,
        ):
            raise RuntimeError(self.error.value.decode())
