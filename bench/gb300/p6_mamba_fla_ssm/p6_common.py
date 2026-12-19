"""Shared GB300 cold-L2 timing, accuracy, and ctypes `libcuda.so.1` launch helpers for Pack 6 (`gb76..gb90`).

Every implementation (Pure-Gödel cubin, `causal_conv1d` CUDA, `mamba_ssm` CUDA/Triton, `fla` Triton,
PyTorch eager, `torch.compile`) is timed with the *identical* protocol:

  per timed iteration:
    1. cold-L2 scrub: overwrite a 256 MiB scratch buffer (GB300 L2 = 129.25 MiB),
    2. `torch.cuda._sleep(spin)` GPU spin enqueued *before* the start event, so the host-side
       enqueue of the measured call (Python wrapper overhead of `fla` / `mamba_ssm` /
       `causal_conv1d` / torch, or the ctypes `cuLaunchKernel` of a Gödel kernel) is hidden
       behind device work. `spin >= 50_000` cycles, and is raised automatically to
       `>= 3x` the measured host enqueue time of the call so multi-kernel Python wrappers can
       never leave the GPU idle inside the timed window,
    3. CUDA start event -> measured call -> CUDA stop event,
  median over `iters` samples (after `warmup` untimed calls).
"""

from __future__ import annotations

import ctypes
import statistics
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch

SCRUB_BYTES = 256 * 1024 * 1024
MIN_SPIN_CYCLES = 50_000
SM_CLOCK_GHZ = 2.07

_scrub: torch.Tensor | None = None


def scrub_buf() -> torch.Tensor:
    global _scrub
    if _scrub is None:
        _scrub = torch.empty(SCRUB_BYTES // 4, dtype=torch.int32, device="cuda")
    return _scrub


def host_enqueue_us(fn: Callable[[], Any], reps: int = 5) -> float:
    """Median host-side wall time to *enqueue* `fn` while the GPU is kept busy by a long spin."""
    samples: List[float] = []
    for _ in range(reps):
        torch.cuda.synchronize()
        torch.cuda._sleep(20_000_000)  # ~10 ms of device work: the enqueue never blocks on the GPU
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
        torch.cuda.synchronize()
    return float(statistics.median(samples))


def bench_cold(fn: Callable[[], Any], warmup: int = 10, iters: int = 50) -> Dict[str, float]:
    """Cold-L2 median latency (us) + min / p90, with an adaptive GPU spin before the start event."""
    sb = scrub_buf()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    enq_us = host_enqueue_us(fn)
    spin = max(MIN_SPIN_CYCLES, int(3.0 * enq_us * SM_CLOCK_GHZ * 1e3))
    evs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    for i in range(iters):
        sb.fill_(i)
        torch.cuda._sleep(spin)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        evs.append((e0, e1))
    torch.cuda.synchronize()
    us = sorted(e0.elapsed_time(e1) * 1000.0 for e0, e1 in evs)
    return {
        "median_us": float(statistics.median(us)),
        "min_us": float(us[0]),
        "p90_us": float(us[min(len(us) - 1, int(0.9 * len(us)))]),
        "host_enqueue_us": round(enq_us, 2),
        "spin_cycles": spin,
    }


class CudaDriver:
    """Minimal ctypes binding of the CUDA Driver API on torch's primary context."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device="cuda")  # make torch create + bind the primary context
        self.modules: Dict[str, ctypes.c_void_p] = {}
        self.funcs: Dict[Tuple[str, str], ctypes.c_void_p] = {}

    def check(self, rc: int, what: str) -> None:
        if rc != 0:
            name = ctypes.c_char_p()
            self.lib.cuGetErrorName(rc, ctypes.byref(name))
            raise RuntimeError(f"{what} failed: {rc} {name.value}")

    def load(self, path: str, fn_name: str, smem: int) -> ctypes.c_void_p:
        key = (path, fn_name)
        if key in self.funcs:
            return self.funcs[key]
        if path not in self.modules:
            data = open(path, "rb").read()
            buf = ctypes.create_string_buffer(data, len(data) + 1)
            mod = ctypes.c_void_p()
            self.check(self.lib.cuModuleLoadData(ctypes.byref(mod), buf), f"cuModuleLoadData({path})")
            self.modules[path] = mod
        fn = ctypes.c_void_p()
        self.check(self.lib.cuModuleGetFunction(ctypes.byref(fn), self.modules[path], fn_name.encode()), f"cuModuleGetFunction({fn_name})")
        if smem > 48 * 1024:
            self.check(self.lib.cuFuncSetAttribute(fn, 8, ctypes.c_int(smem)), "cuFuncSetAttribute(MAX_DYNAMIC_SHARED)")
        self.funcs[key] = fn
        return fn

    def launcher(self, fn: ctypes.c_void_p, grid: Sequence[int], block: int, smem: int, args: Sequence[Any]) -> Callable[[], None]:
        """Pre-pack kernel params; returns a zero-arg closure that launches on torch's current stream."""
        holders: List[Any] = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_uint64(a.data_ptr()))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            elif isinstance(a, tuple) and a[0] == "u64":
                holders.append(ctypes.c_uint64(a[1]))
            else:
                holders.append(ctypes.c_uint32(int(a)))
        params = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        g = list(grid) + [1] * (3 - len(grid))
        lib = self.lib

        def go() -> None:
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            rc = lib.cuLaunchKernel(fn, g[0], g[1], g[2], block, 1, 1, smem, stream, params, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel failed: {rc}")

        go.holders = (holders, params)  # type: ignore[attr-defined]
        return go


def acc_stats(out: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    """Max / mean absolute error, max error relative to max |ref|, and cosine similarity vs an FP32 reference."""
    o = out.detach().float().flatten()
    r = ref.detach().float().flatten()
    diff = (o - r).abs()
    rmax = float(r.abs().max().item())
    cos = torch.nn.functional.cosine_similarity(o.double(), r.double(), dim=0).item() if rmax > 0 else 1.0
    return {
        "max_err": float(diff.max().item()),
        "mean_err": float(diff.mean().item()),
        "rel_max_err": float(diff.max().item()) / max(rmax, 1e-30),
        "ref_absmax": rmax,
        "cos_sim": float(cos),
        "finite": bool(torch.isfinite(o).all().item()),
    }
