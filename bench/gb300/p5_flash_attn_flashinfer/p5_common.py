"""Shared GB300 timing + ctypes `libcuda.so.1` launch helpers for Pack 5 (`gb61..gb75`).

Used by both `bench_p5.py` (venv: torch 2.13 + flashinfer 0.6.17 + FA4 `flash_attn.cute` +
Triton 3.7.1 + Pure-Gödel cubins) and `fa2_p5.py` (system python: torch 2.10 + `flash_attn`
2.7.4 FA2), so every implementation is timed with the *identical* protocol:

  per timed iteration:
    1. cold-L2 scrub: overwrite a 256 MiB scratch buffer (GB300 L2 = 126 MB),
    2. `torch.cuda._sleep(50_000)` GPU spin so the host enqueue of the measured call (Python
       wrapper overhead of flash_attn / flashinfer / torch, or the ctypes cuLaunchKernel of a
       Gödel kernel) is fully hidden behind device work,
    3. CUDA start event -> measured call -> CUDA stop event,
  median over `iters` samples (after `warmup` untimed calls).
"""

from __future__ import annotations

import ctypes
import statistics
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch

SCRUB_BYTES = 256 * 1024 * 1024
SM_SCALE = 1.0 / (128.0 ** 0.5)
SPIN_CYCLES = 50_000

_scrub: torch.Tensor | None = None


def scrub_buf() -> torch.Tensor:
    global _scrub
    if _scrub is None:
        _scrub = torch.empty(SCRUB_BYTES // 4, dtype=torch.int32, device="cuda")
    return _scrub


def bench_cold(fn: Callable[[], Any], warmup: int = 5, iters: int = 30) -> Dict[str, float]:
    """Cold-L2 median latency in microseconds (+ min / p90) with GPU spin before the start event."""
    sb = scrub_buf()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    for i in range(iters):
        sb.fill_(i)
        torch.cuda._sleep(SPIN_CYCLES)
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


CU_TENSOR_MAP_BF16 = 9
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_L2_256B = 3


def encode_tmap_2d(drv: CudaDriver, t: torch.Tensor, cols: int, rows: int, box_rows: int) -> bytes:
    """`cuTensorMapEncodeTiled`: 2D BF16 map over a row-major `[rows, cols]` view, `64 x box_rows` SWIZZLE_128B boxes."""
    buf = (ctypes.c_uint8 * 256)()
    base = (ctypes.addressof(buf) + 63) & ~63  # CUtensorMap must be 64 B aligned
    dims = (ctypes.c_uint64 * 2)(cols, rows)
    strides = (ctypes.c_uint64 * 1)(cols * 2)
    box = (ctypes.c_uint32 * 2)(64, box_rows)
    es = (ctypes.c_uint32 * 2)(1, 1)
    f = drv.lib.cuTensorMapEncodeTiled
    f.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    rc = f(ctypes.c_void_p(base), CU_TENSOR_MAP_BF16, 2, ctypes.c_void_p(t.data_ptr()), dims, strides, box, es, 0,
           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_256B, 0)
    drv.check(rc, "cuTensorMapEncodeTiled")
    return ctypes.string_at(base, 128)


def attn_tmaps(drv: CudaDriver, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_box: int = 64) -> torch.Tensor:
    """Device buffer holding the Q (`64 x 128` box), K and V (`64 x kv_box` boxes) tensor maps at +0 / +128 / +256
    for the tcgen05 attention kernels: BSHD / packed THD tensors viewed as `[tokens, heads * 128]`."""
    tok = q.numel() // (q.shape[-1] * q.shape[-2])
    hq, hk = q.shape[-2], k.shape[-2]
    raw = encode_tmap_2d(drv, q, hq * 128, tok, 128) + encode_tmap_2d(drv, k, hk * 128, tok, kv_box) + encode_tmap_2d(drv, v, hk * 128, tok, kv_box)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()


def acc_stats(out: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    o = out.detach().double().flatten()
    r = ref.detach().double().flatten()
    diff = (o - r).abs()
    cos = torch.nn.functional.cosine_similarity(o, r, dim=0).item() if r.norm() > 0 else (1.0 if o.norm() == 0 else 0.0)
    return {
        "max_err": float(diff.max().item()),
        "mean_err": float(diff.mean().item()),
        "cos_sim": float(cos),
        "finite": bool(torch.isfinite(o).all().item()),
    }


def alibi_slopes(H: int) -> torch.Tensor:
    return torch.tensor([2.0 ** (-8.0 * (h + 1) / H) for h in range(H)], device="cuda", dtype=torch.float32)


def attn_ref_rows(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor, mode: str, slope: float = 0.0) -> torch.Tensor:
    """FP32 reference for one (batch, head): qh/kh/vh [S, D] -> [S, D]."""
    S = qh.shape[0]
    s = (qh.float() @ kh.float().T) * SM_SCALE
    i = torch.arange(S, device="cuda").view(S, 1)
    j = torch.arange(S, device="cuda").view(1, S)
    if mode == "softcap":
        s = 50.0 * torch.tanh(s / 50.0)
    if mode == "alibi":
        s = s + slope * (j - i).float()
    bad = j > i
    if mode == "window":
        bad = bad | (j < i - 511)
    s = s.masked_fill(bad, float("-inf"))
    return torch.softmax(s, dim=-1) @ vh.float()
