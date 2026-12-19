#!/usr/bin/env python3
"""End-to-End Test Suite for Blind Spot #7 (Ecosystem & Interop):
  1. Verified `pkg/ml/dlpack.gl` proofs & unit tests
  2. Live Python zero-copy extension bridge (`godel build --emit pyext`) with
     NumPy, ctypes, memoryview, DLPack `__dlpack__()`, and PyTorch (if installed)
  3. `godel bindgen` on C `union`s & nested anonymous `struct`s + `godel prove` + runtime bit-exact test
  4. `godel pkg` semver matching, `git`/`rev`/`tag`/`branch`/`version` manifests & `godel.lock`
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GODEL = ROOT / "bin" / "godel"
TEST_DIR = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=str(cwd or ROOT), text=True, capture_output=True)
    if check and res.returncode != 0:
        raise AssertionError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def test_1_dlpack_stdlib() -> None:
    print("[1/5] Testing pkg/ml/dlpack.gl (lint, test, prove)...")
    run([str(GODEL), "lint", "--strict", "pkg/ml/dlpack.gl"])
    run([str(GODEL), "test", "--path", "pkg", "pkg/ml/dlpack.gl"])
    res = run([str(GODEL), "prove", "--no-cache", "--path", "pkg", "--strict-slow", "--slow-vc-ms", "500", "pkg/ml/dlpack.gl"])
    assert "[ok] pkg/ml/dlpack.gl" in res.stdout, res.stdout
    print("      PASS:", res.stdout.strip())


def test_2_pyext_zero_copy() -> None:
    print("[2/5] Testing live Python zero-copy extension (--emit pyext)...")
    kernels = TEST_DIR / "pyext_kernels.gl"
    run([str(GODEL), "lint", "--strict", str(kernels)])
    run([str(GODEL), "prove", "--no-cache", "--path", "pkg", "--strict-slow", "--slow-vc-ms", "500", str(kernels)])

    with tempfile.TemporaryDirectory(prefix="bs7_pyext_") as tmp:
        out_dir = Path(tmp) / "pyext_out"
        run([str(GODEL), "build", "--path", "pkg", "--emit", "pyext", str(kernels), "-o", str(out_dir)])
        so_file = out_dir / "_pyext_kernels_native.so"
        old_so_file = out_dir / "pyext_kernels.so"
        py_file = out_dir / "pyext_kernels.py"
        init_file = out_dir / "__init__.py"
        assert so_file.is_file() and so_file.stat().st_size > 0, f"missing {so_file}"
        assert not old_so_file.exists(), f"conflicting {old_so_file} must not exist"
        assert py_file.is_file() and py_file.stat().st_size > 0, f"missing {py_file}"
        assert init_file.is_file(), f"missing {init_file}"

        # Finding #1: ordinary `import pyext_out` with parent dir on sys.path (no PyInit_* ImportError!)
        sys.path.insert(0, str(tmp))
        try:
            importlib.invalidate_caches()
            mod = importlib.import_module("pyext_out")
        finally:
            sys.path.remove(str(tmp))

        # 2a. Scalar IEEE-754 f64
        r_fma = mod.bs7_fma_f64(2.5, 4.0, 1.25)
        assert r_fma == 11.25, f"expected 11.25, got {r_fma}"

        # 2b. Zero-copy NumPy float32 dot product
        rng = np.random.default_rng(42)
        a = rng.standard_normal(257).astype(np.float32)
        b = rng.standard_normal(257).astype(np.float32)
        got_dot = mod.bs7_dot_f32(a, b, a.size)
        exp_dot = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
        assert math.isclose(got_dot, exp_dot, rel_tol=1e-5, abs_tol=1e-4), f"dot mismatch: {got_dot} vs {exp_dot}"

        # Finding #2: raw-buffer marshaling rejects strided views, read-only buffers, and non-CPU tensors
        strided = np.arange(8, dtype=np.float32)[::2]
        ones4 = np.ones(4, dtype=np.float32)
        try:
            mod.bs7_dot_f32(strided, ones4, 4)
            raise AssertionError("expected ValueError for strided NumPy view")
        except ValueError:
            pass
        try:
            mod.bs7_axpy_f32(2.0, ones4, strided, 4)
            raise AssertionError("expected ValueError for strided destination view")
        except ValueError:
            pass
        assert mod.bs7_dot_f32(strided.copy(), ones4, 4) == 12.0

        ro_arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        ro_arr.flags.writeable = False
        try:
            mod.bs7_axpy_f32(2.0, ones4, ro_arr, 4)
            raise AssertionError("expected ValueError for read-only NumPy array")
        except ValueError:
            pass
        assert np.array_equal(ro_arr, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

        try:
            mod.bs7_dot_f32(bytes(16), ones4, 4)
            raise AssertionError("expected ValueError for read-only bytes buffer")
        except ValueError:
            pass
        strided_mv = memoryview(bytearray(32)).cast("f")[::2]
        try:
            mod.bs7_dot_f32(strided_mv, ones4, 4)
            raise AssertionError("expected ValueError for non-contiguous memoryview")
        except ValueError:
            pass

        class _FakeDeviceTensor:
            def __init__(self, dev_type: str, is_cuda: bool, contig: bool = True) -> None:
                self.device = SimpleNamespace(type=dev_type)
                self.is_cuda = is_cuda
                self._contig = contig

            def data_ptr(self) -> int:
                return 0x1000

            def element_size(self) -> int:
                return 4

            def numel(self) -> int:
                return 4

            def is_contiguous(self) -> bool:
                return self._contig

        for bad_t in (
            _FakeDeviceTensor("cuda", True, True),
            _FakeDeviceTensor("mps", False, True),
            _FakeDeviceTensor("cpu", False, False),
        ):
            try:
                mod.bs7_dot_f32(bad_t, ones4, 4)
                raise AssertionError(f"expected ValueError for {bad_t.device}/{bad_t._contig}")
            except ValueError:
                pass

        # 2c. Zero-copy ctypes array AXPY (in-place mutation verifies zero-copy!)
        c_x = (ctypes.c_float * 8)(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        c_y = (ctypes.c_float * 8)(10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
        n_done = mod.bs7_axpy_f32(2.0, c_x, c_y, 8)
        assert n_done == 8
        assert [c_y[i] for i in range(8)] == [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0]

        # 2d. Zero-copy DLPack 2D NumPy tensor via __dlpack__() / DLTensor
        mat = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
        expected_mat = mat.copy() * 3.5
        ptr_before = mat.__array_interface__["data"][0]
        rc = mod.bs7_dlpack_scale_f32(mat, 3.5)
        assert rc == 12, f"dlpack_scale_f32 returned {rc}"
        assert mat.__array_interface__["data"][0] == ptr_before
        assert np.array_equal(mat, expected_mat), f"DLPack mismatch:\n{mat}\nvs\n{expected_mat}"

        # 2e. Explicit DLPack DLTensor via make_dltensor + memoryview + Finding #5 bounds validation
        raw = bytearray(np.array([1.0, -2.0, 4.0, 8.0], dtype=np.float32).tobytes())
        dlt = mod.make_dltensor(memoryview(raw), [4], dtype_code=mod.kDLFloat, bits=32)
        rc2 = mod.bs7_dlpack_scale_f32(dlt, 0.5)
        assert rc2 == 4
        out_arr = np.frombuffer(raw, dtype=np.float32)
        assert np.array_equal(out_arr, np.array([0.5, -1.0, 2.0, 4.0], dtype=np.float32))

        # Round-2 B7: make_dltensor MUST reject non-contiguous/reversed backing buffers even with explicit strides
        rev_arr = np.arange(4, dtype=np.float32)[::-1]
        strided_arr = np.arange(8, dtype=np.float32)[::2]
        rev_mv = memoryview(bytearray(16))[::-1]
        for bad_call in (
            lambda: mod.make_dltensor(bytearray(4), [1024]),
            lambda: mod.make_dltensor(bytearray(16), [2, 2], strides=[1000, 1]),
            lambda: mod.make_dltensor(bytearray(16), [-1]),
            lambda: mod.make_dltensor(bytearray(16), [4], strides=[1, 1]),
            lambda: mod.make_dltensor(bytearray(16), [4], byte_offset=-4),
            lambda: mod.make_dltensor(bytearray(16), [4], byte_offset=4),
            lambda: mod.make_dltensor(rev_arr, [4], strides=[1], writable=True),
            lambda: mod.make_dltensor(strided_arr, [4], strides=[1], writable=True),
            lambda: mod.make_dltensor(rev_mv, [4], strides=[1], writable=True),
        ):
            try:
                bad_call()
                raise AssertionError("expected ValueError from make_dltensor bounds/contiguity validation")
            except ValueError:
                pass
        # Valid sub-buffer, custom strided view of C-contiguous backing buffer, and raw integer pointer must succeed
        ok_sub = mod.make_dltensor(bytearray(16), [3], byte_offset=4)
        assert ok_sub.byte_offset == 4
        ok_strided_on_contig = mod.make_dltensor(np.arange(8, dtype=np.float32), [4], strides=[2], writable=True)
        assert ok_strided_on_contig.ndim == 1
        ok_raw = mod.make_dltensor(0x1000, [1024])
        assert ok_raw.data == 0x1000

        # 2f. Optional PyTorch DLPack test if installed
        try:
            import torch  # type: ignore

            t = torch.arange(1, 9, dtype=torch.float32).reshape(2, 4)
            rc_t = mod.bs7_dlpack_scale_f32(t, 2.0)
            assert rc_t == 8
            assert torch.equal(t, torch.arange(1, 9, dtype=torch.float32).reshape(2, 4) * 2.0)
            torch_note = "+ PyTorch"
        except ImportError:
            torch_note = "(torch not installed)"

        # Finding #4: `--emit pyext --linker=cc --link-obj external.o`
        ext_c = Path(tmp) / "ext_helper.c"
        ext_o = Path(tmp) / "ext_helper.o"
        ext_c.write_text("#include <stdint.h>\nint64_t bs7_c_triple_add(int64_t x, int64_t y) { return x * 3 + y; }\n")
        run(["cc", "-fPIC", "-O2", "-c", str(ext_c), "-o", str(ext_o)])
        ext_gl = Path(tmp) / "pyext_extlink.gl"
        ext_gl.write_text(
            "module pyext_extlink\n\n"
            '@[extern_c("bs7_c_triple_add")]\n'
            "fn bs7_c_triple_add(x: i64, y: i64) -> i64 ! FFI\n\n"
            "@[export_c]\n"
            "fn py_call_ext(x: i64, y: i64) -> i64 ! FFI = bs7_c_triple_add(x, y)\n"
        )
        ext_pkg_dir = Path(tmp) / "extlink_pkg"
        run([str(GODEL), "build", "--emit", "pyext", "--linker=cc", "--link-obj", str(ext_o), str(ext_gl), "-o", str(ext_pkg_dir)])
        assert (ext_pkg_dir / "_pyext_extlink_native.so").is_file()
        assert (ext_pkg_dir / "pyext_extlink.py").is_file()
        assert (ext_pkg_dir / "__init__.py").is_file()
        sys.path.insert(0, str(tmp))
        try:
            importlib.invalidate_caches()
            ext_mod = importlib.import_module("extlink_pkg")
        finally:
            sys.path.remove(str(tmp))
        assert ext_mod.py_call_ext(10, 7) == 37, f"expected 37, got {ext_mod.py_call_ext(10, 7)}"

        # Finding #11 + Round-2 S8 & S9:
        #   - Python keyword parameter & function names (`lambda`, `from`, `class`, `self`, `_keep`)
        #   - Collision-safe export escaping (`class` + `class_`, `DLTensor` + `DLTensor_`, duplicate-free `__all__`)
        #   - Valid primed Gödel identifiers (`x'`, `x_p`) sanitized and deduplicated cleanly
        kw_gl = Path(tmp) / "pyext_kw.gl"
        kw_gl.write_text(
            "module pyext_kw\n\n"
            "@[export_c]\n"
            "fn py_kw_sum(lambda: u64, from: u64, self: u64, _keep: u64) -> u64 = lambda +% from +% self +% _keep\n\n"
            '@[export_c("class")]\n'
            "fn exported_class_fn(lambda: u64) -> u64 = lambda +% 1\n\n"
            '@[export_c("class_")]\n'
            "fn exported_class_under_fn(x: u64) -> u64 = x +% 100\n\n"
            '@[export_c("DLTensor")]\n'
            "fn exported_dltensor_fn(x: u64) -> u64 = x +% 7\n\n"
            '@[export_c("DLTensor_")]\n'
            "fn exported_dltensor_under_fn(x: u64) -> u64 = x +% 70\n\n"
            "@[export_c]\n"
            "fn primed_add(x': u64, x_p: u64) -> u64 = x' +% x_p\n"
        )
        kw_pkg_dir = Path(tmp) / "kw_pkg"
        run([str(GODEL), "build", "--emit", "pyext", str(kw_gl), "-o", str(kw_pkg_dir)])
        sys.path.insert(0, str(tmp))
        try:
            importlib.invalidate_caches()
            kw_mod = importlib.import_module("kw_pkg")
        finally:
            sys.path.remove(str(tmp))
        assert kw_mod.py_kw_sum(10, 20, 30, 40) == 100
        assert kw_mod.class_(41) == 42
        assert kw_mod.class__1(41) == 141
        assert kw_mod.DLTensor_(3) == 10
        assert kw_mod.DLTensor__1(3) == 73
        assert kw_mod.primed_add(10, 32) == 42
        assert kw_mod.primed_add(x_p=13, x_p_1=29) == 42
        kw_lib = kw_mod.load()
        assert kw_lib.class_(41) == 42
        assert kw_lib.class__1(41) == 141
        assert kw_lib.primed_add(5, 6) == 11
        assert len(kw_mod.__all__) == len(set(kw_mod.__all__)), f"duplicate entries in __all__: {kw_mod.__all__}"
        for expected_sym in ("class_", "class__1", "DLTensor_", "DLTensor__1", "primed_add", "DLTensor"):
            assert expected_sym in kw_mod.__all__, f"missing {expected_sym} in __all__: {kw_mod.__all__}"

        # Round-3 R3-S3 & R3-S4:
        #   - R3-S3: Python special/private (`__hidden`, `__file__`, `__new__`) and internal names (`_lib`, `_fn_0`)
        #     are normalized (`fn__...` / `_`-suffixed) before dedup, preserving class/module dunders & avoiding mangling.
        #   - R3-S4: Native symbols colliding with `CDLL` attributes (`_handle`, `_name`, `__getitem__`) are resolved
        #     via `self._lib["<raw>"]` once in `__init__` and stored in `self._fn_<idx>` with argtypes/restype intact.
        r3_gl = Path(tmp) / "pyext_r3.gl"
        r3_gl.write_text(
            "module pyext_r3\n\n"
            '@[export_c("__hidden")]\n'
            "fn exp_hidden(x: u64) -> u64 = x +% 11\n\n"
            '@[export_c("fn__hidden")]\n'
            "fn exp_fn_hidden_collide(x: u64) -> u64 = x +% 22\n\n"
            '@[export_c("__file__")]\n'
            "fn exp_file(x: u64) -> u64 = x +% 33\n\n"
            '@[export_c("__new__")]\n'
            "fn exp_new(x: u64) -> u64 = x +% 44\n\n"
            '@[export_c("_lib")]\n'
            "fn exp_lib_attr(x: u64) -> u64 = x +% 55\n\n"
            '@[export_c("_fn_0")]\n'
            "fn exp_slot_attr(x: u64) -> u64 = x +% 66\n\n"
            '@[export_c("_handle")]\n'
            "fn exp_cdll_handle(a: f64, b: f64) -> f64 = a + b\n\n"
            '@[export_c("_name")]\n'
            "fn exp_cdll_name(x: u64) -> u64 = x *% 11\n\n"
            '@[export_c("__getitem__")]\n'
            "fn exp_cdll_getitem(x: u64) -> u64 = x *% 10 +% 9\n"
        )
        r3_pkg_dir = Path(tmp) / "r3_pyext_pkg"
        run([str(GODEL), "build", "--emit", "pyext", str(r3_gl), "-o", str(r3_pkg_dir)])
        r3_py_src = (r3_pkg_dir / "pyext_r3.py").read_text()
        assert "getattr(self._lib" not in r3_py_src, f"R3-S4 violation: getattr(self._lib found:\n{r3_py_src}"
        assert "self._lib['_handle']" in r3_py_src, f"R3-S4 violation: missing CDLL subscript lookup:\n{r3_py_src}"
        assert "self._fn_0" in r3_py_src, f"R3-S4 violation: missing cached self._fn_0:\n{r3_py_src}"
        sys.path.insert(0, str(tmp))
        try:
            importlib.invalidate_caches()
            r3_mod = importlib.import_module("r3_pyext_pkg")
        finally:
            sys.path.remove(str(tmp))
        assert isinstance(r3_mod.__file__, str) and r3_mod.__file__.endswith("__init__.py")
        assert r3_mod.fn__hidden(10) == 21
        assert r3_mod.fn__hidden_1(10) == 32
        assert r3_mod.fn__file__(10) == 43
        assert r3_mod.fn__new__(10) == 54
        assert r3_mod._lib_(10) == 65
        assert r3_mod._fn_0_(10) == 76
        assert r3_mod._handle(2.5, 1.5) == 4.0
        assert r3_mod._name(7) == 77
        assert r3_mod.fn__getitem__(9) == 99
        r3_lib = r3_mod.load()
        assert r3_lib.fn__hidden(10) == 21
        assert r3_lib.fn__hidden_1(10) == 32
        assert r3_lib.fn__file__(10) == 43
        assert r3_lib.fn__new__(10) == 54
        assert r3_lib._lib_(10) == 65
        assert r3_lib._fn_0_(10) == 76
        assert r3_lib._handle(3.25, 0.75) == 4.0
        assert r3_lib._name(6) == 66
        assert r3_lib.fn__getitem__(5) == 59
        assert len(r3_mod.__all__) == len(set(r3_mod.__all__))
        for sym in ("fn__hidden", "fn__hidden_1", "fn__file__", "fn__new__", "_lib_", "_fn_0_", "_handle", "_name", "fn__getitem__"):
            assert sym in r3_mod.__all__, f"missing {sym} in __all__: {r3_mod.__all__}"

        print(f"      PASS: ordinary import, strided/ro/device guards, make_dltensor bounds/B7, --linker=cc --link-obj, collision-safe S8/S9 & R3-S3/R3-S4 escaping/CDLL lookup, DLPack {torch_note}!")


def test_3_bindgen_unions_anon_structs() -> None:
    print("[3/5] Testing godel bindgen on C unions & nested anonymous structs...")
    hdr = TEST_DIR / "union_anon.h"
    with tempfile.TemporaryDirectory(prefix="bs7_bindgen_") as tmp:
        out_gl = Path(tmp) / "union_anon_bind.gl"
        run([str(GODEL), "bindgen", str(hdr), "--module", "union_anon_bind", "-o", str(out_gl)])
        src = out_gl.read_text()

        assert "unsupported" not in src.lower(), f"unexpected unsupported marker:\n{src}"
        assert "skipped struct Packet" not in src, f"Packet should not be skipped:\n{src}"
        assert "struct FloatBits {" in src and "raw: [u32; 1]" in src, src
        assert "struct TaggedVal {" in src and "raw: [u64; 1]" in src, src
        assert "fn FloatBits.read_f(" in src and "fn FloatBits.write_f(" in src, src
        assert "fn FloatBits.read_u(" in src and "fn FloatBits.write_u(" in src, src
        assert "fn TaggedVal.read_f64_val(" in src and "fn TaggedVal.write_f64_val(" in src, src
        assert "__AnonStruct_" in src, f"expected synthesized __AnonStruct_N:\n{src}"
        assert "__AnonUnion_" in src, f"expected synthesized __AnonUnion_N:\n{src}"
        assert "struct Packet {" in src, src
        assert '@[extern_c("process_packet")]' in src, src

        # Generated file must pass godel check, lint --strict, and godel prove!
        run([str(GODEL), "check", str(out_gl)])
        run([str(GODEL), "lint", "--strict", str(out_gl)])
        pres = run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(out_gl)])
        assert "[ok]" in pres.stdout, pres.stdout

        # Also execute generated union typed read/write helpers in a live Gödel test!
        harness = Path(tmp) / "test_union_runtime.gl"
        harness.write_text(
            "module test_union_runtime\n"
            "import union_anon_bind\n\n"
            "test \"union float/u32 bit reinterpretation and anon struct fields\" {\n"
            "  var fb: FloatBits = { raw: [0; 1] }\n"
            "  FloatBits.write_f(&fb, 1.5)\n"
            "  assert FloatBits.read_u(fb) == 0x3fc00000\n"
            "  FloatBits.write_i(&fb, -1)\n"
            "  assert FloatBits.read_u(fb) == 0xffffffff\n"
            "  var tv: TaggedVal = { raw: [0; 1] }\n"
            "  TaggedVal.write_f64_val(&tv, -2.5)\n"
            "  assert TaggedVal.read_f64_val(tv) == -2.5\n"
            "  assert TaggedVal.read_u64_val(tv) == 0xc004000000000000\n"
            "}\n"
        )
        run([str(GODEL), "test", "--lib", tmp, str(harness)])

        # Finding #8: C union bitfields (exact masked unsigned accessors, signed bitfields skipped safely)
        bf_hdr = Path(tmp) / "union_bf.h"
        bf_hdr.write_text(
            "union BitU {\n"
            "  unsigned int bits : 1;\n"
            "  unsigned int tag : 4;\n"
            "  int signed_bits : 3;\n"
            "  unsigned char c;\n"
            "};\n"
        )
        bf_gl = Path(tmp) / "union_bf_bind.gl"
        run([str(GODEL), "bindgen", str(bf_hdr), "--module", "union_bf_bind", "-o", str(bf_gl)])
        bf_src = bf_gl.read_text()
        assert "fn BitU.read_bits(" in bf_src and "& 1" in bf_src, bf_src
        assert "fn BitU.read_tag(" in bf_src and "& 15" in bf_src, bf_src
        assert "skipped bitfield union member 'signed_bits'" in bf_src, bf_src
        assert "fn BitU.read_signed_bits(" not in bf_src, bf_src
        run([str(GODEL), "check", str(bf_gl)])
        run([str(GODEL), "lint", "--strict", str(bf_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(bf_gl)])

        bf_test = Path(tmp) / "test_union_bf_runtime.gl"
        bf_test.write_text(
            "module test_union_bf_runtime\n"
            "import union_bf_bind\n\n"
            'test "union bitfield masked read and write" {\n'
            "  var u: BitU = { raw: [0; 1] }\n"
            "  BitU.write_c(&u, 254)\n"
            "  assert BitU.read_bits(u) == 0\n"
            "  assert BitU.read_tag(u) == 14\n"
            "  BitU.write_bits(&u, 1)\n"
            "  assert BitU.read_bits(u) == 1\n"
            "  assert BitU.read_c(u) == 255\n"
            "  BitU.write_bits(&u, 3)\n"
            "  assert BitU.read_bits(u) == 1\n"
            "  BitU.write_bits(&u, 0)\n"
            "  assert BitU.read_c(u) == 254\n"
            "}\n"
        )
        run([str(GODEL), "test", "--lib", tmp, str(bf_test)])

        # Round-2 S7 + Round-3 R3-S5: Nested bitfield structs inside unions MUST match native C sizeof/alignof
        nested_bf_hdr = Path(tmp) / "nested_union_bf.h"
        nested_bf_c_decls = (
            "union U {\n"
            "    struct { unsigned int a:1; unsigned int b:3; };\n"
            "    unsigned int raw;\n"
            "};\n"
            "union U2 {\n"
            "    struct { unsigned int a:20; unsigned int b:20; };\n"
            "    unsigned int raw;\n"
            "};\n"
            "union U3 {\n"
            "    struct { unsigned int a:1; unsigned int :0; unsigned int b:1; };\n"
            "    unsigned int raw;\n"
            "};\n"
            "union U4 {\n"
            "    struct __attribute__((packed)) { unsigned int a:1; unsigned int b:3; };\n"
            "    unsigned char raw;\n"
            "};\n"
        )
        nested_bf_hdr.write_text(nested_bf_c_decls)

        # Query real host C compiler for ground-truth sizeof / alignof
        probe_c = Path(tmp) / "probe_bf.c"
        probe_bin = Path(tmp) / "probe_bf"
        probe_c.write_text(
            "#include <stdio.h>\n"
            + nested_bf_c_decls
            + 'int main(void) { printf("%zu,%zu;%zu,%zu;%zu,%zu;%zu,%zu\\n", '
            "sizeof(union U), _Alignof(union U), "
            "sizeof(union U2), _Alignof(union U2), "
            "sizeof(union U3), _Alignof(union U3), "
            "sizeof(union U4), _Alignof(union U4)); return 0; }\n"
        )
        run(["cc", str(probe_c), "-o", str(probe_bin)])
        probe_out = run([str(probe_bin)]).stdout.strip()
        c_layouts = [tuple(int(x) for x in pair.split(",")) for pair in probe_out.split(";")]
        assert c_layouts == [(4, 4), (8, 4), (8, 4), (1, 1)], f"unexpected C layouts: {c_layouts}"

        nested_bf_gl = Path(tmp) / "nested_bf_bind.gl"
        run([str(GODEL), "bindgen", str(nested_bf_hdr), "--module", "nested_bf_bind", "-o", str(nested_bf_gl)])
        nested_src = nested_bf_gl.read_text()
        expected_raws = {"U": "[u32; 1]", "U2": "[u32; 2]", "U3": "[u32; 2]", "U4": "[u8; 1]"}
        for uname, (csz, cal) in zip(("U", "U2", "U3", "U4"), c_layouts):
            assert f"// C union {uname} (size = {csz}, align = {cal})" in nested_src, f"ABI mismatch for {uname}:\n{nested_src}"
            assert f"struct {uname} {{\n  raw: {expected_raws[uname]}\n}}" in nested_src, f"backing layout mismatch for {uname}:\n{nested_src}"
        assert "  a: u32" not in nested_src and "  b: u32" not in nested_src, f"raw scalar bitfield fields must not be emitted:\n{nested_src}"
        run([str(GODEL), "check", str(nested_bf_gl)])
        run([str(GODEL), "lint", "--strict", str(nested_bf_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(nested_bf_gl)])

        nested_test = Path(tmp) / "test_nested_bf_runtime.gl"
        nested_test.write_text(
            "module test_nested_bf_runtime\n"
            "import nested_bf_bind\n\n"
            'test "nested bitfield union ABI size and raw accessors" {\n'
            "  var u: U = { raw: [0; 1] }\n"
            "  U.write_raw(&u, 0x12345678)\n"
            "  assert U.read_raw(u) == 0x12345678\n"
            "  var u4: U4 = { raw: [0; 1] }\n"
            "  U4.write_raw(&u4, 15)\n"
            "  assert U4.read_raw(u4) == 15\n"
            "}\n"
        )
        run([str(GODEL), "test", "--lib", tmp, str(nested_test)])

        # Round-3 R3-S5: Compiled native alignment & field offsets for nested 4-byte/align-4 union
        # and packed zero-width bitfield struct MUST match real host C compiler offsets!
        r3_s5_hdr = Path(tmp) / "r3_s5_align.h"
        r3_s5_decls = (
            "union Align4U {\n"
            "    unsigned int u;\n"
            "    float f;\n"
            "};\n"
            "struct __attribute__((packed)) PackedZeroBF {\n"
            "    unsigned int a:1;\n"
            "    unsigned int :0;\n"
            "    unsigned int b:1;\n"
            "};\n"
            "struct WrapAlign4U {\n"
            "    unsigned int head[1];\n"
            "    union Align4U val;\n"
            "    unsigned int tail[1];\n"
            "};\n"
            "struct StrideAlign4U {\n"
            "    union Align4U val;\n"
            "    unsigned char tail[1];\n"
            "};\n"
            "struct WrapPackedZeroBF {\n"
            "    unsigned int head[1];\n"
            "    struct PackedZeroBF bf;\n"
            "    unsigned int tail[1];\n"
            "};\n"
            "struct StridePackedZeroBF {\n"
            "    struct PackedZeroBF bf;\n"
            "    unsigned char tail[1];\n"
            "};\n"
        )
        r3_s5_hdr.write_text(r3_s5_decls)
        s5_probe_c = Path(tmp) / "probe_r3_s5.c"
        s5_probe_bin = Path(tmp) / "probe_r3_s5"
        s5_probe_c.write_text(
            "#include <stdio.h>\n#include <stddef.h>\n"
            + r3_s5_decls
            + 'int main(void) { printf("%zu,%zu,%zu,%zu,%zu,%zu\\n", '
            "offsetof(struct WrapAlign4U, val), offsetof(struct WrapAlign4U, tail), sizeof(struct StrideAlign4U), "
            "offsetof(struct WrapPackedZeroBF, bf), offsetof(struct WrapPackedZeroBF, tail), sizeof(struct StridePackedZeroBF)); return 0; }\n"
        )
        run(["cc", str(s5_probe_c), "-o", str(s5_probe_bin)])
        s5_c_vals = [int(x) for x in run([str(s5_probe_bin)]).stdout.strip().split(",")]
        assert s5_c_vals[0:3] == [4, 8, 8], f"unexpected C union offsets: {s5_c_vals}"

        r3_s5_gl = Path(tmp) / "r3_s5_bind.gl"
        run([str(GODEL), "bindgen", str(r3_s5_hdr), "--module", "r3_s5_bind", "-o", str(r3_s5_gl)])
        run([str(GODEL), "check", str(r3_s5_gl)])
        run([str(GODEL), "lint", "--strict", str(r3_s5_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r3_s5_gl)])

        s5_gl_probe = Path(tmp) / "probe_r3_s5_gl.gl"
        s5_gl_bin = Path(tmp) / "probe_r3_s5_gl"
        s5_gl_probe.write_text(
            "module probe_r3_s5_gl\n"
            "import std.io\n"
            "import std.sync\n"
            "import r3_s5_bind\n\n"
            "fn main() ! {IO, Alloc} {\n"
            "  var wu: WrapAlign4U = { head: [1], val: { raw: [0; 1] }, tail: [2] }\n"
            "  let wu_val = slice_ptr(wu.val.raw[..]) -% slice_ptr(wu.head[..])\n"
            "  let wu_tail = slice_ptr(wu.tail[..]) -% slice_ptr(wu.head[..])\n"
            "  var su_arr: [StrideAlign4U; 2] = [{ val: { raw: [0; 1] }, tail: [1] }, { val: { raw: [0; 1] }, tail: [2] }]\n"
            "  let su_stride = slice_ptr(su_arr[1].val.raw[..]) -% slice_ptr(su_arr[0].val.raw[..])\n"
            "  var wb: WrapPackedZeroBF = { head: [1], bf: { raw: [0; 2] }, tail: [2] }\n"
            "  let wb_bf = slice_ptr(wb.bf.raw[..]) -% slice_ptr(wb.head[..])\n"
            "  let wb_tail = slice_ptr(wb.tail[..]) -% slice_ptr(wb.head[..])\n"
            "  var sb_arr: [StridePackedZeroBF; 2] = [{ bf: { raw: [0; 2] }, tail: [1] }, { bf: { raw: [0; 2] }, tail: [2] }]\n"
            "  let sb_stride = slice_ptr(sb_arr[1].bf.raw[..]) -% slice_ptr(sb_arr[0].bf.raw[..])\n"
            '  println(f"{wu_val},{wu_tail},{su_stride},{wb_bf},{wb_tail},{sb_stride}")\n'
            "}\n"
        )
        # Note: if host is x86_64, PackedZeroBF has raw: [u8; 5] so only use [0; 2] on aarch64
        if s5_c_vals[4] == 12:
            run([str(GODEL), "build", "--path", tmp, str(s5_gl_probe), "-o", str(s5_gl_bin)])
            s5_gl_vals = [int(x) for x in run([str(s5_gl_bin)]).stdout.strip().split(",")]
            assert s5_gl_vals == s5_c_vals, f"R3-S5 compiled offset mismatch: godel={s5_gl_vals} vs cc={s5_c_vals}"

        # Round-3 R3-S6, R3-S7, R3-S8:
        #   - R3-S6: Partially parsed bitfield width (`a:1 ? 20 : 1`) fails closed.
        #   - R3-S7: Unknown/unsupported ordinary member (`__int128`) in bitfield struct/union fails closed.
        #   - R3-S8: Transitive skipped-type fixed-point closure skips dependent typedef chains & outer structs/unions.
        r3_fail_hdr = Path(tmp) / "r3_fail_closed.h"
        r3_fail_hdr.write_text(
            "struct PartialBF {\n"
            "    unsigned a:1 ? 20 : 1;\n"
            "    unsigned b:20;\n"
            "};\n"
            "struct PartialAnonBF {\n"
            "    unsigned :1 ? 20 : 1;\n"
            "    unsigned b:20;\n"
            "};\n"
            "struct WideBF {\n"
            "    __int128 x;\n"
            "    unsigned a:1;\n"
            "};\n"
            "union WideU {\n"
            "    __int128 x;\n"
            "    unsigned a:1;\n"
            "};\n"
            "typedef struct WideBF WideAlias;\n"
            "typedef WideAlias WideAlias2;\n"
            "struct OuterUsesSkipped {\n"
            "    WideAlias2 x;\n"
            "    unsigned int ok;\n"
            "};\n"
            "union OuterUnionUsesSkipped {\n"
            "    WideAlias2 x;\n"
            "    unsigned int raw;\n"
            "};\n"
            "struct GoodKeep {\n"
            "    unsigned int ok;\n"
            "};\n"
        )
        r3_fail_gl = Path(tmp) / "r3_fail_closed_bind.gl"
        run([str(GODEL), "bindgen", str(r3_fail_hdr), "--module", "r3_fail_closed_bind", "-o", str(r3_fail_gl)])
        fail_src = r3_fail_gl.read_text()
        for skipped_s in ("PartialBF", "PartialAnonBF", "WideBF", "OuterUsesSkipped"):
            assert f"// skipped struct {skipped_s}:" in fail_src, f"expected skipped struct {skipped_s}:\n{fail_src}"
            assert f"struct {skipped_s} {{" not in fail_src, f"{skipped_s} must not be emitted:\n{fail_src}"
        for skipped_u in ("WideU", "OuterUnionUsesSkipped"):
            assert f"// skipped union {skipped_u}:" in fail_src, f"expected skipped union {skipped_u}:\n{fail_src}"
            assert f"struct {skipped_u} {{" not in fail_src, f"{skipped_u} must not be emitted:\n{fail_src}"
        assert "type WideAlias " not in fail_src and "type WideAlias2 " not in fail_src, f"dangling skipped typedef emitted:\n{fail_src}"
        assert "struct GoodKeep {" in fail_src, f"valid struct GoodKeep should still be emitted:\n{fail_src}"
        run([str(GODEL), "check", str(r3_fail_gl)])
        run([str(GODEL), "lint", "--strict", str(r3_fail_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r3_fail_gl)])

        # Round-3 R3-S9: Explicit target-ABI-aware `: 0` bitfield test (AArch64 8/4 vs x86-64 5/1)
        r3_s9_test = Path(tmp) / "test_r3_s9_abi.gl"
        r3_s9_test.write_text(
            "module test_r3_s9_abi\n"
            "import std.text\n"
            "import std.vec\n"
            "import godelc.cli.bindgen\n\n"
            "fn bytes_contains(hay: Vec<u8>, needle: str) -> bool {\n"
            "  let nb = needle.as_bytes\n"
            "  if nb.len == 0 or hay.len < nb.len {\n"
            "    return false\n"
            "  }\n"
            "  for i in 0..hay.len - nb.len + 1 {\n"
            "    var ok = true\n"
            "    for j in 0..nb.len {\n"
            "      if ok and hay[i + j] != nb[j] {\n"
            "        ok = false\n"
            "      }\n"
            "    }\n"
            "    if ok {\n"
            "      return true\n"
            "    }\n"
            "  }\n"
            "  false\n"
            "}\n\n"
            'test "R3-S9 zero-width bitfield ABI: AArch64 (8/4) vs x86-64 (5/1)" {\n'
            '  let hdr = Vec.from_slice("struct __attribute__((packed)) ZeroBF { unsigned a:1; unsigned :0; unsigned b:1; };\\n".as_bytes())\n'
            '  let out_a64 = bindgen_header_bytes_for_abi(hdr, Vec.from_slice("z_a64".as_bytes()), Vec.from_slice("z.h".as_bytes()), BgAbiAarch64)\n'
            '  assert bytes_contains(out_a64, "// C bitfield struct ZeroBF (size = 8, align = 4; raw bitfield fields omitted)")\n'
            '  assert bytes_contains(out_a64, "raw: [u32; 2]")\n'
            '  let out_x64 = bindgen_header_bytes_for_abi(hdr, Vec.from_slice("z_x64".as_bytes()), Vec.from_slice("z.h".as_bytes()), BgAbiX86_64)\n'
            '  assert bytes_contains(out_x64, "// C bitfield struct ZeroBF (size = 5, align = 1; raw bitfield fields omitted)")\n'
            '  assert bytes_contains(out_x64, "raw: [u8; 5]")\n'
            "}\n"
        )
        run([str(GODEL), "test", str(r3_s9_test)])

        # Round-3 R3-S10 & R3-S11:
        #   - R3-S10: Packed union bitfields size `(w+7)/8` (1 byte for `unsigned a:1; unsigned char raw;`)
        #     with out-of-bounds base-type accessors safely omitted.
        #   - R3-S11: Per-field `__attribute__((packed))` parsed & applied `(1, 1)`, unknown field attrs fail closed.
        r3_pack_hdr = Path(tmp) / "r3_packed_bf.h"
        r3_pack_decls = (
            "union __attribute__((packed)) PackedUnionBF {\n"
            "    unsigned a:1;\n"
            "    unsigned char raw;\n"
            "};\n"
            "union PackedUnionBF2 {\n"
            "    unsigned a:9;\n"
            "    unsigned char raw;\n"
            "} __attribute__((packed));\n"
            "struct PerFieldPackedBF {\n"
            "    unsigned a:1 __attribute__((packed));\n"
            "    unsigned b:3 __attribute__((packed));\n"
            "};\n"
            "union PerFieldPackedU {\n"
            "    unsigned a:1 __attribute__((packed));\n"
            "    unsigned char raw;\n"
            "};\n"
        )
        r3_pack_hdr.write_text(
            r3_pack_decls
            + "struct PerFieldUnknownAttr {\n"
            "    unsigned a:1 __attribute__((aligned(16)));\n"
            "    unsigned b:3;\n"
            "};\n"
        )
        pack_probe_c = Path(tmp) / "probe_r3_pack.c"
        pack_probe_bin = Path(tmp) / "probe_r3_pack"
        pack_probe_c.write_text(
            "#include <stdio.h>\n"
            + r3_pack_decls
            + 'int main(void) { printf("%zu,%zu;%zu,%zu;%zu,%zu;%zu,%zu\\n", '
            "sizeof(union PackedUnionBF), _Alignof(union PackedUnionBF), "
            "sizeof(union PackedUnionBF2), _Alignof(union PackedUnionBF2), "
            "sizeof(struct PerFieldPackedBF), _Alignof(struct PerFieldPackedBF), "
            "sizeof(union PerFieldPackedU), _Alignof(union PerFieldPackedU)); return 0; }\n"
        )
        run(["cc", str(pack_probe_c), "-o", str(pack_probe_bin)])
        pack_c_layouts = [tuple(int(x) for x in pair.split(",")) for pair in run([str(pack_probe_bin)]).stdout.strip().split(";")]
        assert pack_c_layouts == [(1, 1), (2, 1), (1, 1), (1, 1)], f"unexpected C packed layouts: {pack_c_layouts}"

        r3_pack_gl = Path(tmp) / "r3_pack_bind.gl"
        run([str(GODEL), "bindgen", str(r3_pack_hdr), "--module", "r3_pack_bind", "-o", str(r3_pack_gl)])
        pack_src = r3_pack_gl.read_text()
        assert "// C union PackedUnionBF (size = 1, align = 1)" in pack_src, pack_src
        assert "struct PackedUnionBF {\n  raw: [u8; 1]\n}" in pack_src, pack_src
        assert "fn PackedUnionBF.read_a(" not in pack_src, f"out-of-bounds u32 accessor must be omitted:\n{pack_src}"
        assert "fn PackedUnionBF.read_raw(" in pack_src, pack_src
        assert "// C union PackedUnionBF2 (size = 2, align = 1)" in pack_src, pack_src
        assert "struct PackedUnionBF2 {\n  raw: [u8; 2]\n}" in pack_src, pack_src
        assert "// C bitfield struct PerFieldPackedBF (size = 1, align = 1; raw bitfield fields omitted)" in pack_src, pack_src
        assert "struct PerFieldPackedBF {\n  raw: [u8; 1]\n}" in pack_src, pack_src
        assert "// C union PerFieldPackedU (size = 1, align = 1)" in pack_src, pack_src
        assert "struct PerFieldPackedU {\n  raw: [u8; 1]\n}" in pack_src, pack_src
        assert "// skipped struct PerFieldUnknownAttr:" in pack_src, pack_src
        assert "struct PerFieldUnknownAttr {" not in pack_src, pack_src
        run([str(GODEL), "check", str(r3_pack_gl)])
        run([str(GODEL), "lint", "--strict", str(r3_pack_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r3_pack_gl)])

        pack_rt_test = Path(tmp) / "test_r3_pack_runtime.gl"
        pack_rt_test.write_text(
            "module test_r3_pack_runtime\n"
            "import r3_pack_bind\n\n"
            'test "packed union bitfield safe raw accessor" {\n'
            "  var pu: PackedUnionBF = { raw: [0; 1] }\n"
            "  PackedUnionBF.write_raw(&pu, 7)\n"
            "  assert PackedUnionBF.read_raw(pu) == 7\n"
            "  var pfu: PerFieldPackedU = { raw: [0; 1] }\n"
            "  PerFieldPackedU.write_raw(&pfu, 5)\n"
            "  assert PerFieldPackedU.read_raw(pfu) == 5\n"
            "}\n"
        )
        run([str(GODEL), "test", "--lib", tmp, str(pack_rt_test)])

        # Round-4 R4-S4: 1-byte prefix before nested union & packed zero-width bitfield struct
        # MUST NOT be reordered by mach.gl descending-alignment sort; emitted exact C-layout raw
        # backing struct + byte-offset accessors MUST match real cc sizeof, alignof, and offsetof!
        r4_s4_hdr = Path(tmp) / "r4_s4_wrap.h"
        r4_s4_decls = (
            "#include <stdint.h>\n"
            "union R4U {\n"
            "    uint32_t u;\n"
            "    float f;\n"
            "};\n"
            "struct __attribute__((packed)) R4PackedZero {\n"
            "    unsigned int a:1;\n"
            "    unsigned int :0;\n"
            "    unsigned int b:1;\n"
            "};\n"
            "struct R4Wrap {\n"
            "    uint8_t tag;\n"
            "    union R4U u;\n"
            "    uint8_t tail;\n"
            "};\n"
            "struct R4WrapBF {\n"
            "    uint8_t tag;\n"
            "    struct R4PackedZero p;\n"
            "    uint8_t tail;\n"
            "};\n"
        )
        r4_s4_hdr.write_text(r4_s4_decls)
        r4_s4_probe_c = Path(tmp) / "probe_r4_s4.c"
        r4_s4_probe_bin = Path(tmp) / "probe_r4_s4"
        r4_s4_probe_c.write_text(
            "#include <stdio.h>\n#include <stddef.h>\n"
            + r4_s4_decls
            + 'int main(void) { printf("%zu,%zu,%zu,%zu,%zu;%zu,%zu,%zu,%zu,%zu\\n", '
            "sizeof(struct R4Wrap), _Alignof(struct R4Wrap), "
            "offsetof(struct R4Wrap, tag), offsetof(struct R4Wrap, u), offsetof(struct R4Wrap, tail), "
            "sizeof(struct R4WrapBF), _Alignof(struct R4WrapBF), "
            "offsetof(struct R4WrapBF, tag), offsetof(struct R4WrapBF, p), offsetof(struct R4WrapBF, tail)); return 0; }\n"
        )
        run(["cc", str(r4_s4_probe_c), "-o", str(r4_s4_probe_bin)])
        r4_s4_c_parts = [
            tuple(int(x) for x in seg.split(","))
            for seg in run([str(r4_s4_probe_bin)]).stdout.strip().split(";")
        ]
        wrap_c, wrapbf_c = r4_s4_c_parts[0], r4_s4_c_parts[1]
        assert wrap_c == (12, 4, 0, 4, 8), f"unexpected C R4Wrap layout: {wrap_c}"

        r4_s4_gl = Path(tmp) / "r4_s4_bind.gl"
        run([str(GODEL), "bindgen", str(r4_s4_hdr), "--module", "r4_s4_bind", "-o", str(r4_s4_gl)])
        r4_s4_src = r4_s4_gl.read_text()
        assert f"// C struct R4Wrap (size = {wrap_c[0]}, align = {wrap_c[1]}; exact C-layout raw backing)" in r4_s4_src, r4_s4_src
        assert f"//   tag @ offset {wrap_c[2]} (size = 1, align = 1)" in r4_s4_src, r4_s4_src
        assert f"//   u @ offset {wrap_c[3]} (size = 4, align = 4)" in r4_s4_src, r4_s4_src
        assert f"//   tail @ offset {wrap_c[4]} (size = 1, align = 1)" in r4_s4_src, r4_s4_src
        assert "struct R4Wrap {\n  raw: [u32; 3]\n}" in r4_s4_src, r4_s4_src
        if wrapbf_c == (16, 4, 0, 4, 12):
            assert "// C struct R4WrapBF (size = 16, align = 4; exact C-layout raw backing)" in r4_s4_src, r4_s4_src
            assert "//   tag @ offset 0 (size = 1, align = 1)" in r4_s4_src, r4_s4_src
            assert "//   p @ offset 4 (size = 8, align = 4)" in r4_s4_src, r4_s4_src
            assert "//   tail @ offset 12 (size = 1, align = 1)" in r4_s4_src, r4_s4_src
            assert "struct R4WrapBF {\n  raw: [u32; 4]\n}" in r4_s4_src, r4_s4_src
        run([str(GODEL), "check", str(r4_s4_gl)])
        run([str(GODEL), "lint", "--strict", str(r4_s4_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r4_s4_gl)])

        # Live native stride + byte-offset accessor + C FFI interop check for R4-S4
        if wrapbf_c == (16, 4, 0, 4, 12):
            r4_s4_c_helper = Path(tmp) / "r4_s4_ffi.c"
            r4_s4_c_obj = Path(tmp) / "r4_s4_ffi.o"
            r4_s4_c_helper.write_text(
                r4_s4_decls
                + "uint64_t r4_check_wrap(const struct R4Wrap *w) {\n"
                + "    return ((uint64_t)w->tag) | ((uint64_t)w->u.u << 8) | ((uint64_t)w->tail << 40);\n"
                + "}\n"
                + "uint64_t r4_check_wrap_bf(const struct R4WrapBF *w) {\n"
                + "    return ((uint64_t)w->tag) | ((uint64_t)w->tail << 8);\n"
                + "}\n"
            )
            run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(r4_s4_c_helper), "-o", str(r4_s4_c_obj)])
            r4_s4_gl_probe = Path(tmp) / "probe_r4_s4_gl.gl"
            r4_s4_gl_bin = Path(tmp) / "probe_r4_s4_gl"
            r4_s4_gl_probe.write_text(
                "module probe_r4_s4_gl\n"
                "import std.io\n"
                "import std.sync\n"
                "import r4_s4_bind\n\n"
                '@[extern_c("r4_check_wrap")]\n'
                "fn r4_check_wrap(p: u64) -> u64 ! FFI\n\n"
                '@[extern_c("r4_check_wrap_bf")]\n'
                "fn r4_check_wrap_bf(p: u64) -> u64 ! FFI\n\n"
                "fn main() ! {IO, Alloc, FFI} {\n"
                "  var ws: [R4Wrap; 2] = [{ raw: [0; 3] }, { raw: [0; 3] }]\n"
                "  let w_stride = slice_ptr(ws[1].raw[..]) -% slice_ptr(ws[0].raw[..])\n"
                "  var w: R4Wrap = { raw: [0; 3] }\n"
                "  R4Wrap.write_tag(&w, 0x2a)\n"
                "  var u: R4U = { raw: [0; 1] }\n"
                "  R4U.write_u(&u, 0x11223344)\n"
                "  R4Wrap.write_u(&w, u)\n"
                "  R4Wrap.write_tail(&w, 0x7b)\n"
                "  let c_w = r4_check_wrap(slice_ptr(w.raw[..]))\n"
                "  let rd_ok: u64 = if R4Wrap.read_tag(w) == 0x2a and R4U.read_u(R4Wrap.read_u(w)) == 0x11223344 and R4Wrap.read_tail(w) == 0x7b { 1 } else { 0 }\n"
                "  var wbs: [R4WrapBF; 2] = [{ raw: [0; 4] }, { raw: [0; 4] }]\n"
                "  let wb_stride = slice_ptr(wbs[1].raw[..]) -% slice_ptr(wbs[0].raw[..])\n"
                "  var wb: R4WrapBF = { raw: [0; 4] }\n"
                "  R4WrapBF.write_tag(&wb, 0x55)\n"
                "  R4WrapBF.write_tail(&wb, 0x99)\n"
                "  let c_wb = r4_check_wrap_bf(slice_ptr(wb.raw[..]))\n"
                "  let wb_ok: u64 = if R4WrapBF.read_tag(wb) == 0x55 and R4WrapBF.read_tail(wb) == 0x99 and (wb.raw[3] & 0xff) == 0x99 { 1 } else { 0 }\n"
                '  println(f"{w_stride},{wb_stride},{c_w},{rd_ok},{c_wb},{wb_ok}")\n'
                "}\n"
            )
            run([str(GODEL), "build", "--path", tmp, "--linker=cc", "--link-obj", str(r4_s4_c_obj), str(r4_s4_gl_probe), "-o", str(r4_s4_gl_bin)])
            r4_s4_out = [int(x) for x in run([str(r4_s4_gl_bin)]).stdout.strip().split(",")]
            exp_cw = 0x2A | (0x11223344 << 8) | (0x7B << 40)
            exp_cwb = 0x55 | (0x99 << 8)
            assert r4_s4_out == [12, 16, exp_cw, 1, exp_cwb, 1], f"R4-S4 native/FFI mismatch: {r4_s4_out}"

        # Round-4 R4-S5: Partial enum initializers (`WIDTH = 1 ? 20 : 1`) MUST NOT publish partial constants
        # and MUST invalidate subsequent implicit enumerators until the next explicit known initializer!
        r4_s5_hdr = Path(tmp) / "r4_s5_enum.h"
        r4_s5_hdr.write_text(
            "enum R4Enum {\n"
            "    R4_OK = 4,\n"
            "    R4_WIDTH = 1 ? 20 : 1,\n"
            "    R4_AFTER_BAD,\n"
            "    R4_RESET = 7,\n"
            "    R4_AFTER_RESET\n"
            "};\n"
            "struct R4BadEnumBF {\n"
            "    unsigned a:R4_WIDTH;\n"
            "    unsigned b:20;\n"
            "};\n"
            "struct R4BadImplicitEnumBF {\n"
            "    unsigned a:R4_AFTER_BAD;\n"
            "    unsigned b:4;\n"
            "};\n"
            "struct R4GoodResetEnumBF {\n"
            "    unsigned a:R4_AFTER_RESET;\n"
            "    unsigned b:1;\n"
            "};\n"
        )
        r4_s5_gl = Path(tmp) / "r4_s5_bind.gl"
        run([str(GODEL), "bindgen", str(r4_s5_hdr), "--module", "r4_s5_bind", "-o", str(r4_s5_gl)])
        r4_s5_src = r4_s5_gl.read_text()
        assert "const R4_OK: i32 = 4\n" in r4_s5_src, r4_s5_src
        assert "const R4_WIDTH" not in r4_s5_src, f"partial enum const R4_WIDTH must not be emitted:\n{r4_s5_src}"
        assert "const R4_AFTER_BAD" not in r4_s5_src, f"implicit post-unknown const R4_AFTER_BAD must not be emitted:\n{r4_s5_src}"
        assert "const R4_RESET: i32 = 7\n" in r4_s5_src, r4_s5_src
        assert "const R4_AFTER_RESET: i32 = 8\n" in r4_s5_src, r4_s5_src
        assert "// skipped struct R4BadEnumBF:" in r4_s5_src and "struct R4BadEnumBF {" not in r4_s5_src, r4_s5_src
        assert "// skipped struct R4BadImplicitEnumBF:" in r4_s5_src and "struct R4BadImplicitEnumBF {" not in r4_s5_src, r4_s5_src
        assert "// C bitfield struct R4GoodResetEnumBF (size = 4, align = 4;" in r4_s5_src, r4_s5_src
        run([str(GODEL), "check", str(r4_s5_gl)])
        run([str(GODEL), "lint", "--strict", str(r4_s5_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r4_s5_gl)])

        # Round-4 R4-S6: Unknown array dimensions (`sizeof(int)`, `1 ? 4 : 1`) MUST fail closed
        # on structs, unions, typedefs, and transitive dependents!
        r4_s6_hdr = Path(tmp) / "r4_s6_arr.h"
        r4_s6_hdr.write_text(
            "struct R4SizeofArrBF {\n"
            "    unsigned char a[sizeof(int)];\n"
            "    unsigned b:1;\n"
            "};\n"
            "struct R4TernaryArrBF {\n"
            "    unsigned char a[1 ? 4 : 1];\n"
            "    unsigned b:1;\n"
            "};\n"
            "union R4UnknownArrU {\n"
            "    unsigned char a[sizeof(int)];\n"
            "    unsigned int raw;\n"
            "};\n"
            "struct R4PlainUnknownArr {\n"
            "    unsigned char a[1 ? 4 : 1];\n"
            "    unsigned int x;\n"
            "};\n"
            "struct R4TransitiveUnknownArr {\n"
            "    struct R4SizeofArrBF inner;\n"
            "    unsigned int ok;\n"
            "};\n"
            "struct R4GoodArr {\n"
            "    unsigned char a[4];\n"
            "    unsigned b:1;\n"
            "};\n"
        )
        r4_s6_gl = Path(tmp) / "r4_s6_bind.gl"
        run([str(GODEL), "bindgen", str(r4_s6_hdr), "--module", "r4_s6_bind", "-o", str(r4_s6_gl)])
        r4_s6_src = r4_s6_gl.read_text()
        for sk in ("R4SizeofArrBF", "R4TernaryArrBF", "R4PlainUnknownArr", "R4TransitiveUnknownArr"):
            assert f"// skipped struct {sk}:" in r4_s6_src and f"struct {sk} {{" not in r4_s6_src, r4_s6_src
        assert "// skipped union R4UnknownArrU:" in r4_s6_src and "struct R4UnknownArrU {" not in r4_s6_src, r4_s6_src
        assert "// C bitfield struct R4GoodArr (size = 8, align = 4;" in r4_s6_src, r4_s6_src
        run([str(GODEL), "check", str(r4_s6_gl)])
        run([str(GODEL), "lint", "--strict", str(r4_s6_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r4_s6_gl)])

        # Round-4 R4-S7: Unnamed x86-64 union bitfields occupy `(w + 7) / 8` with align 1
        # (`unsigned :3` -> `1/1`, `unsigned long long :9` -> `2/1`), while AArch64 retains base-type size/align.
        r4_s7_test = Path(tmp) / "test_r4_s7_abi.gl"
        r4_s7_test.write_text(
            "module test_r4_s7_abi\n"
            "import std.text\n"
            "import std.vec\n"
            "import godelc.cli.bindgen\n\n"
            "fn bytes_contains(hay: Vec<u8>, needle: str) -> bool {\n"
            "  let nb = needle.as_bytes\n"
            "  if nb.len == 0 or hay.len < nb.len {\n"
            "    return false\n"
            "  }\n"
            "  for i in 0..hay.len - nb.len + 1 {\n"
            "    var ok = true\n"
            "    for j in 0..nb.len {\n"
            "      if ok and hay[i + j] != nb[j] {\n"
            "        ok = false\n"
            "      }\n"
            "    }\n"
            "    if ok {\n"
            "      return true\n"
            "    }\n"
            "  }\n"
            "  false\n"
            "}\n\n"
            'test "R4-S7 unnamed union bitfields: x86-64 (1/1, 2/1) vs AArch64 (4/4, 8/8)" {\n'
            '  let hdr = Vec.from_slice("union U1 { unsigned :3; unsigned char raw; };\\nunion U2 { unsigned long long :9; unsigned char raw; };\\n".as_bytes())\n'
            '  let out_x64 = bindgen_header_bytes_for_abi(hdr, Vec.from_slice("u_x64".as_bytes()), Vec.from_slice("u.h".as_bytes()), BgAbiX86_64)\n'
            '  assert bytes_contains(out_x64, "// C union U1 (size = 1, align = 1)")\n'
            '  assert bytes_contains(out_x64, "struct U1 {\\n  raw: [u8; 1]\\n}")\n'
            '  assert bytes_contains(out_x64, "// C union U2 (size = 2, align = 1)")\n'
            '  assert bytes_contains(out_x64, "struct U2 {\\n  raw: [u8; 2]\\n}")\n'
            '  let out_a64 = bindgen_header_bytes_for_abi(hdr, Vec.from_slice("u_a64".as_bytes()), Vec.from_slice("u.h".as_bytes()), BgAbiAarch64)\n'
            '  assert bytes_contains(out_a64, "// C union U1 (size = 4, align = 4)")\n'
            '  assert bytes_contains(out_a64, "struct U1 {\\n  raw: [u32; 1]\\n}")\n'
            '  assert bytes_contains(out_a64, "// C union U2 (size = 8, align = 8)")\n'
            '  assert bytes_contains(out_a64, "struct U2 {\\n  raw: [u64; 1]\\n}")\n'
            "}\n"
        )
        run([str(GODEL), "test", str(r4_s7_test)])

        # Round-4 R4-S8: Attribute-only macros (`#define PACK __attribute__((packed))`,
        # `#define AL16 __attribute__((aligned(16)))`, `#define ALIGNAS16 _Alignas(16)`) MUST NOT be dropped!
        r4_s8_hdr = Path(tmp) / "r4_s8_attr_macro.h"
        r4_s8_packed_decls = (
            "#define R4_API_EXPORT\n"
            "#define R4_PACK __attribute__((packed))\n"
            "#define R4_AL16 __attribute__((aligned(16)))\n"
            "#define R4_ALIGNAS16 _Alignas(16)\n"
            "struct R4_PACK R4MacroPackedBF {\n"
            "    unsigned a:1;\n"
            "    unsigned b:3;\n"
            "};\n"
            "struct R4MacroFieldPackedBF {\n"
            "    unsigned a:1 R4_PACK;\n"
            "    unsigned b:3 R4_PACK;\n"
            "};\n"
            "union R4MacroPackedU {\n"
            "    unsigned a:1;\n"
            "    unsigned char raw;\n"
            "} R4_PACK;\n"
        )
        r4_s8_hdr.write_text(
            r4_s8_packed_decls
            + "struct R4MacroAl16Field {\n"
            + "    unsigned a:1 R4_AL16;\n"
            + "    unsigned b:3;\n"
            + "};\n"
            + "struct R4_AL16 R4MacroAl16Record {\n"
            + "    unsigned a:1;\n"
            + "    unsigned b:3;\n"
            + "};\n"
            + "struct R4MacroAlignasField {\n"
            + "    R4_ALIGNAS16 unsigned int x;\n"
            + "    unsigned a:1;\n"
            + "};\n"
            + "R4_API_EXPORT int r4_api_ok(int x);\n"
        )
        r4_s8_probe_c = Path(tmp) / "probe_r4_s8.c"
        r4_s8_probe_bin = Path(tmp) / "probe_r4_s8"
        r4_s8_probe_c.write_text(
            "#include <stdio.h>\n"
            + r4_s8_packed_decls
            + 'int main(void) { printf("%zu,%zu;%zu,%zu;%zu,%zu\\n", '
            "sizeof(struct R4MacroPackedBF), _Alignof(struct R4MacroPackedBF), "
            "sizeof(struct R4MacroFieldPackedBF), _Alignof(struct R4MacroFieldPackedBF), "
            "sizeof(union R4MacroPackedU), _Alignof(union R4MacroPackedU)); return 0; }\n"
        )
        run(["cc", str(r4_s8_probe_c), "-o", str(r4_s8_probe_bin)])
        r4_s8_c = [tuple(int(x) for x in seg.split(",")) for seg in run([str(r4_s8_probe_bin)]).stdout.strip().split(";")]
        assert r4_s8_c == [(1, 1), (1, 1), (1, 1)], f"unexpected C R4-S8 packed layouts: {r4_s8_c}"

        r4_s8_gl = Path(tmp) / "r4_s8_bind.gl"
        run([str(GODEL), "bindgen", str(r4_s8_hdr), "--module", "r4_s8_bind", "-o", str(r4_s8_gl)])
        r4_s8_src = r4_s8_gl.read_text()
        assert "// C bitfield struct R4MacroPackedBF (size = 1, align = 1;" in r4_s8_src, r4_s8_src
        assert "struct R4MacroPackedBF {\n  raw: [u8; 1]\n}" in r4_s8_src, r4_s8_src
        assert "// C bitfield struct R4MacroFieldPackedBF (size = 1, align = 1;" in r4_s8_src, r4_s8_src
        assert "struct R4MacroFieldPackedBF {\n  raw: [u8; 1]\n}" in r4_s8_src, r4_s8_src
        assert "// C union R4MacroPackedU (size = 1, align = 1)" in r4_s8_src, r4_s8_src
        assert "struct R4MacroPackedU {\n  raw: [u8; 1]\n}" in r4_s8_src, r4_s8_src
        for sk in ("R4MacroAl16Field", "R4MacroAl16Record", "R4MacroAlignasField"):
            assert f"// skipped struct {sk}:" in r4_s8_src and f"struct {sk} {{" not in r4_s8_src, r4_s8_src
        assert '@[extern_c("r4_api_ok")]\nfn r4_api_ok(x: i32) -> i32 ! FFI' in r4_s8_src, r4_s8_src
        run([str(GODEL), "check", str(r4_s8_gl)])
        run([str(GODEL), "lint", "--strict", str(r4_s8_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r4_s8_gl)])

        # Round-4 R4-S9: Typedef attributes (`aligned(16)`, typedef-level `packed`) MUST fail closed on
        # the typedef (and transitive dependents) and MUST NOT be misapplied onto the underlying record!
        r4_s9_hdr = Path(tmp) / "r4_s9_typedef_attr.h"
        r4_s9_decls = (
            "typedef unsigned int R4Word __attribute__((aligned(16)));\n"
            "struct R4UsesWord {\n"
            "    R4Word x;\n"
            "    unsigned a:1;\n"
            "};\n"
            "typedef struct R4RecNotPacked {\n"
            "    unsigned a:1;\n"
            "    unsigned b:3;\n"
            "} R4RecNotPackedAlias __attribute__((packed));\n"
            "typedef __attribute__((packed)) struct R4LeadNotPacked {\n"
            "    unsigned a:1;\n"
            "    unsigned b:3;\n"
            "} R4LeadNotPackedAlias;\n"
            "struct R4UsesRecTag {\n"
            "    struct R4RecNotPacked r;\n"
            "};\n"
            "struct R4UsesBadPackedAlias {\n"
            "    R4RecNotPackedAlias r;\n"
            "};\n"
            "typedef struct R4RecAl16 {\n"
            "    unsigned a:1;\n"
            "    unsigned b:3;\n"
            "} R4RecAl16Alias __attribute__((aligned(16)));\n"
            "struct R4UsesRecAl16Alias {\n"
            "    R4RecAl16Alias r;\n"
            "};\n"
        )
        r4_s9_hdr.write_text(r4_s9_decls)
        r4_s9_probe_c = Path(tmp) / "probe_r4_s9.c"
        r4_s9_probe_bin = Path(tmp) / "probe_r4_s9"
        r4_s9_probe_c.write_text(
            "#include <stdio.h>\n"
            + r4_s9_decls
            + 'int main(void) { printf("%zu,%zu;%zu,%zu\\n", '
            "sizeof(struct R4RecNotPacked), _Alignof(struct R4RecNotPacked), "
            "sizeof(struct R4LeadNotPacked), _Alignof(struct R4LeadNotPacked)); return 0; }\n"
        )
        run(["cc", "-Wno-attributes", str(r4_s9_probe_c), "-o", str(r4_s9_probe_bin)])
        r4_s9_c = [tuple(int(x) for x in seg.split(",")) for seg in run([str(r4_s9_probe_bin)]).stdout.strip().split(";")]
        assert r4_s9_c == [(4, 4), (4, 4)], f"unexpected C R4-S9 record layouts: {r4_s9_c}"

        r4_s9_gl = Path(tmp) / "r4_s9_bind.gl"
        run([str(GODEL), "bindgen", str(r4_s9_hdr), "--module", "r4_s9_bind", "-o", str(r4_s9_gl)])
        r4_s9_src = r4_s9_gl.read_text()
        assert "type R4Word " not in r4_s9_src, f"aligned(16) typedef R4Word must be skipped:\n{r4_s9_src}"
        assert "// skipped struct R4UsesWord:" in r4_s9_src and "struct R4UsesWord {" not in r4_s9_src, r4_s9_src
        assert "// C bitfield struct R4RecNotPacked (size = 4, align = 4;" in r4_s9_src, r4_s9_src
        assert "struct R4RecNotPacked {\n  raw: [u32; 1]\n}" in r4_s9_src, r4_s9_src
        assert "// C bitfield struct R4LeadNotPacked (size = 4, align = 4;" in r4_s9_src, r4_s9_src
        assert "struct R4LeadNotPacked {\n  raw: [u32; 1]\n}" in r4_s9_src, r4_s9_src
        assert "type R4RecNotPackedAlias " not in r4_s9_src, r4_s9_src
        assert "type R4LeadNotPackedAlias " not in r4_s9_src, r4_s9_src
        assert "type R4RecAl16Alias " not in r4_s9_src, r4_s9_src
        assert "// skipped struct R4UsesBadPackedAlias:" in r4_s9_src and "struct R4UsesBadPackedAlias {" not in r4_s9_src, r4_s9_src
        assert "// skipped struct R4UsesRecAl16Alias:" in r4_s9_src and "struct R4UsesRecAl16Alias {" not in r4_s9_src, r4_s9_src
        assert "struct R4UsesRecTag {" in r4_s9_src, r4_s9_src
        run([str(GODEL), "check", str(r4_s9_gl)])
        run([str(GODEL), "lint", "--strict", str(r4_s9_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r4_s9_gl)])

        # Round-5 R5-S1: Attribute macros apply strictly at their active declaration point (#undef & redef both directions)
        r5_s1_hdr = Path(tmp) / "r5_s1_redef.h"
        r5_s1_hdr.write_text(
            "#define R5PACK\n"
            "struct R5UnpackedFirst { unsigned a:1 R5PACK; unsigned b:3 R5PACK; };\n"
            "#undef R5PACK\n"
            "#define R5PACK __attribute__((packed))\n"
            "struct R5PackedSecond { unsigned a:1 R5PACK; unsigned b:3 R5PACK; };\n"
            "#undef R5PACK\n"
            "#define R5PACK\n"
            "struct R5UnpackedThird { unsigned a:1 R5PACK; unsigned b:3 R5PACK; };\n"
        )
        r5_s1_gl = Path(tmp) / "r5_s1_bind.gl"
        run([str(GODEL), "bindgen", str(r5_s1_hdr), "--module", "r5_s1_bind", "-o", str(r5_s1_gl)])
        r5_s1_src = r5_s1_gl.read_text()
        assert "// C bitfield struct R5UnpackedFirst (size = 4, align = 4;" in r5_s1_src, r5_s1_src
        assert "// C bitfield struct R5PackedSecond (size = 1, align = 1;" in r5_s1_src, r5_s1_src
        assert "// C bitfield struct R5UnpackedThird (size = 4, align = 4;" in r5_s1_src, r5_s1_src
        run([str(GODEL), "check", str(r5_s1_gl)])
        run([str(GODEL), "lint", "--strict", str(r5_s1_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r5_s1_gl)])

        # Round-5 R5-S2: Ordinary reorder-sensitive sibling struct inside union-containing Outer gets exact C layout!
        r5_s2_hdr = Path(tmp) / "r5_s2_sibling.h"
        r5_s2_decls = (
            "struct R5Inner {\n"
            "    unsigned char prefix;\n"
            "    unsigned int value;\n"
            "    unsigned char suffix;\n"
            "};\n"
            "union R5U { unsigned int raw; };\n"
            "struct R5Outer {\n"
            "    struct R5Inner x;\n"
            "    union R5U y;\n"
            "};\n"
        )
        r5_s2_hdr.write_text(r5_s2_decls)
        r5_s2_probe_c = Path(tmp) / "probe_r5_s2.c"
        r5_s2_probe_bin = Path(tmp) / "probe_r5_s2"
        r5_s2_probe_c.write_text(
            "#include <stdio.h>\n#include <stddef.h>\n"
            + r5_s2_decls
            + 'int main(void) { printf("%zu,%zu,%zu\\n", sizeof(struct R5Inner), offsetof(struct R5Outer, y), sizeof(struct R5Outer)); return 0; }\n'
        )
        run(["cc", str(r5_s2_probe_c), "-o", str(r5_s2_probe_bin)])
        r5_s2_c = [int(x) for x in run([str(r5_s2_probe_bin)]).stdout.strip().split(",")]
        assert r5_s2_c == [12, 12, 16], f"unexpected C R5-S2 layout: {r5_s2_c}"
        r5_s2_gl = Path(tmp) / "r5_s2_bind.gl"
        run([str(GODEL), "bindgen", str(r5_s2_hdr), "--module", "r5_s2_bind", "-o", str(r5_s2_gl)])
        r5_s2_src = r5_s2_gl.read_text()
        assert "// C struct R5Inner (size = 12, align = 4; exact C-layout raw backing)" in r5_s2_src, r5_s2_src
        assert "struct R5Inner {\n  raw: [u32; 3]\n}" in r5_s2_src, r5_s2_src
        run([str(GODEL), "check", str(r5_s2_gl)])
        run([str(GODEL), "lint", "--strict", str(r5_s2_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r5_s2_gl)])

        # Round-5 R5-S3: Enum with unknown enumerator value fails closed (no guessed `type E = i32`, propagates to structs/FFI)
        r5_s3_hdr = Path(tmp) / "r5_s3_enum_unk.h"
        r5_s3_hdr.write_text(
            "enum R5BigEnum {\n"
            "    R5_KNOWN = 3,\n"
            "    R5_BIG = 1 ? (1ULL << 40) : 1,\n"
            "    R5_LATER = 5\n"
            "};\n"
            "typedef enum R5BigEnum R5BigAlias;\n"
            "struct R5UsesBigEnum {\n"
            "    enum R5BigEnum e;\n"
            "    unsigned b:1;\n"
            "};\n"
            "int r5_take_big(enum R5BigEnum e);\n"
        )
        r5_s3_gl = Path(tmp) / "r5_s3_bind.gl"
        run([str(GODEL), "bindgen", str(r5_s3_hdr), "--module", "r5_s3_bind", "-o", str(r5_s3_gl)])
        r5_s3_src = r5_s3_gl.read_text()
        assert "type R5BigEnum " not in r5_s3_src, f"unknown-enumerator enum must not guess i32:\n{r5_s3_src}"
        assert "// skipped enum type R5BigEnum:" in r5_s3_src, r5_s3_src
        assert "type R5BigAlias " not in r5_s3_src, r5_s3_src
        assert "// skipped struct R5UsesBigEnum:" in r5_s3_src and "struct R5UsesBigEnum {" not in r5_s3_src, r5_s3_src
        assert "// skipped function r5_take_big:" in r5_s3_src, r5_s3_src
        assert "const R5_KNOWN: i32 = 3\n" in r5_s3_src and "const R5_LATER: i32 = 5\n" in r5_s3_src, r5_s3_src
        run([str(GODEL), "check", str(r5_s3_gl)])
        run([str(GODEL), "lint", "--strict", str(r5_s3_gl)])
        run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(r5_s3_gl)])

        print("      PASS: C unions + nested anonymous structs + union & nested-struct bitfields (S7 + R3-S5..R3-S11 + R4-S4..R4-S9) match cc sizeof/offsets, proved, and executed bit-exact!")


def test_5_pkg_semver_and_git_manifests() -> None:
    print("[4/4] Testing godel pkg semver & git/version manifests + lockfile...")
    semver_gl = TEST_DIR / "pkg_semver_test.gl"
    run([str(GODEL), "lint", "--strict", str(semver_gl)])
    run([str(GODEL), "test", "--root", str(ROOT), "--path", str(ROOT), str(semver_gl)])
    run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--root", str(ROOT), "--path", str(ROOT), str(semver_gl)])

    with tempfile.TemporaryDirectory(prefix="bs7_pkg_") as tmp:
        root = Path(tmp)
        native_bin = root / "pkg_semver_native"
        run([str(GODEL), "build", "--root", str(ROOT), "--path", str(ROOT), str(semver_gl), "-o", str(native_bin)])
        nres = run([str(native_bin)])
        assert "PKG_SEMVER_NATIVE_OK" in nres.stdout, nres.stdout

        dep_dir = root / "dep_math"
        (dep_dir / "src").mkdir(parents=True)
        (dep_dir / "Godel.toml").write_text('[package]\nname = "dep_math"\nversion = "1.4.2"\n')
        (dep_dir / "src" / "lib.gl").write_text(
            "module dep_math\nfn inc_safe(x: u32) -> u32\n  requires x < 1000\n  ensures result == x + 1\n{ x + 1 }\n"
        )

        app_dir = root / "app"
        (app_dir / "src").mkdir(parents=True)
        (app_dir / "src" / "main.gl").write_text("module app\nfn main() -> u32 = 0\n")

        # 5a. Satisfied semver + git dep (rev, tag, branch) locks and verifies cleanly
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            'dep_math = { path = "../dep_math", version = "^1.2.0", proved = true }\n'
            'remote_lib = { git = "https://github.com/example/remote_lib.git", rev = "abc1234", version = ">=0.1.0" }\n'
            'tagged_lib = { git = "https://github.com/example/tagged_lib.git", tag = "v1.0.0" }\n'
            'branch_lib = { git = "https://github.com/example/branch_lib.git", branch = "main" }\n'
        )
        run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")])
        lock_txt = (app_dir / "Godel.lock").read_text()
        assert 'version = "1.4.2"' in lock_txt, lock_txt
        assert 'source = "path+../dep_math"' in lock_txt, lock_txt
        assert "proved = true" in lock_txt and "proof_sha256 =" in lock_txt, lock_txt
        assert 'source = "git+https://github.com/example/remote_lib.git#rev=abc1234"' in lock_txt, lock_txt
        assert 'rev = "abc1234"' in lock_txt, lock_txt
        assert 'source = "git+https://github.com/example/tagged_lib.git#tag=v1.0.0"' in lock_txt, lock_txt
        assert 'source = "git+https://github.com/example/branch_lib.git#branch=main"' in lock_txt, lock_txt
        v_res = run([str(GODEL), "pkg", "verify", "--manifest", str(app_dir / "Godel.toml")])
        assert "1 package verified" in v_res.stdout and "3 remote metadata-only (unfetched)" in v_res.stdout, v_res.stdout

        # 5b. Unsatisfied semver constraint fails cleanly with error[pkg-semver]
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            'dep_math = { path = "../dep_math", version = "^2.0.0" }\n'
        )
        bad = run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")], check=False)
        assert bad.returncode != 0, "expected semver mismatch failure"
        assert "pkg-semver" in bad.stderr, f"expected pkg-semver error, got:\n{bad.stderr}"

        # 5c. Finding #3: remote/unfetched git dependency with proved = true MUST fail closed on lock & verify
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            'unfetched_proved = { git = "https://github.com/example/nonexistent.git", rev = "deadbeef", proved = true }\n'
        )
        bad_git_lock = run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")], check=False)
        assert bad_git_lock.returncode != 0, f"expected fail-closed lock for proved remote git dep:\n{bad_git_lock.stdout}\n{bad_git_lock.stderr}"
        assert "pkg-proof" in bad_git_lock.stderr, bad_git_lock.stderr

        # 5d. Package-level require_proved = true with unfetched git dep MUST fail closed on lock
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\nrequire_proved = true\n\n'
            "[dependencies]\n"
            'unfetched_dep = { git = "https://github.com/example/nonexistent.git", rev = "deadbeef" }\n'
        )
        bad_req_lock = run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")], check=False)
        assert bad_req_lock.returncode != 0, "expected fail-closed lock when require_proved = true has remote git dep"

        # 5e. Lock a non-proved remote git dep -> verify reports 0 packages verified (metadata-only),
        #     and switching manifest to require_proved = true / proved = true fails closed on verify!
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            'unfetched_dep = { git = "https://github.com/example/nonexistent.git", rev = "deadbeef" }\n'
        )
        run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")])
        v_meta = run([str(GODEL), "pkg", "verify", "--manifest", str(app_dir / "Godel.toml")])
        assert "0 packages verified" in v_meta.stdout, f"remote metadata-only dep must not report verified:\n{v_meta.stdout}"
        assert "1 remote metadata-only (unfetched)" in v_meta.stdout, v_meta.stdout

        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\nrequire_proved = true\n\n'
            "[dependencies]\n"
            'unfetched_dep = { git = "https://github.com/example/nonexistent.git", rev = "deadbeef" }\n'
        )
        bad_req_verify = run([str(GODEL), "pkg", "verify", "--manifest", str(app_dir / "Godel.toml")], check=False)
        assert bad_req_verify.returncode != 0, "expected fail-closed verify when require_proved = true has remote git dep"

        # 5f. Finding #7: malformed semver requirement (`=1.2.3-`) rejected by manifest parser
        (app_dir / "Godel.toml").write_text(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            'dep_math = { path = "../dep_math", version = "=1.2.3-" }\n'
        )
        bad_sv = run([str(GODEL), "pkg", "lock", "--manifest", str(app_dir / "Godel.toml")], check=False)
        assert bad_sv.returncode != 0, "expected malformed semver =1.2.3- to be rejected"
        print("      PASS: semver prerelease/malformed + remote proved fail-closed + honest verify + Godel.lock passed!")


def main() -> None:
    test_1_dlpack_stdlib()
    test_2_pyext_zero_copy()
    test_3_bindgen_unions_anon_structs()
    test_5_pkg_semver_and_git_manifests()
    print("\nALL 4 BLIND SPOT #7 END-TO-END TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
