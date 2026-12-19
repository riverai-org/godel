# Suite500 Benchmark Contract & Schema (`bench/suite500/SCHEMA.md`)

Every benchmark in `bench/suite500/` (`b0001`..`b0500`, 20 domains totaling 500 programs) consists of a paired, self-contained Gödel 2.0 implementation and C17 reference implementation obeying this contract.

---

## 1. Directory Layout & File Naming

```text
bench/suite500/
  domains.json                          # Canonical 500-benchmark catalog (20 domains)
  run_suite500.py                       # Parallel compile, idiom gate, checksum & timing runner
  SCHEMA.md                             # This specification
  README.md                             # Suite overview & usage
  d01_open_classics/
    gl/b0001_nbody.gl
    c/b0001_nbody.c
    ...
  ...
  d20_number_theory_sim_games/
    gl/b0500_<slug>.gl
    c/b0500_<slug>.c
```

- Every benchmark ID `bNNNN` (`b0001`..`b0500`) belongs to one domain `dXX_<domain>` (`d01`..`d20`, contiguous ID ranges per domain).
- Paths are strictly:
  - Gödel: `bench/suite500/<domain>/gl/<id>_<slug>.gl`
  - C17:   `bench/suite500/<domain>/c/<id>_<slug>.c`
- Slugs match `^[a-z][a-z0-9_]*$` and are unique within each domain.

---

## 2. Deterministic Self-Contained Execution

- **Zero external files, zero network I/O, zero CLI flags required.** Both binaries run directly with no arguments and exit with status `0`.
- **Deterministic input synthesis:** All inputs are generated in-memory from fixed 64-bit seeds using canonical `SplitMix64` (never `rand()`, wall-clock time, or `/dev/urandom`).
- **Target wall-clock duration:** `~8–35 ms` per run on modern ARM64 (e.g., Neoverse-V2 / Apple Silicon) and `x86_64` (Zen 4) CPUs — long enough to dwarf process startup while fast enough to benchmark all 500 programs cleanly.
- **No dead-code elimination:** The final printed `checksum=<u64>` must depend causally on the full computed result (via 64-bit FNV-1a or SplitMix64 mixing).

### Canonical `SplitMix64` & `FNV-1a` Reference

**C17 (`c/bNNNN_<slug>.c`):**
```c
static inline uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static inline uint64_t fnv1a_u64(uint64_t h, uint64_t x) {
  return (h ^ x) * 0x100000001b3ULL;
}
```

**Gödel 2.0 (`gl/bNNNN_<slug>.gl`):**
```godel
//! Brief module summary: algorithm, concrete scale, and checksum semantics.
module bench.suite500.dXX_domain.gl.bNNNN_slug
import std.format.{println}
import std.io.{IO}
import std.seq.*

const FNV_OFFSET: u64 = 0xcbf29ce484222325
const FNV_PRIME: u64 = 0x100000001b3

struct Rng {
  state: u64,
}

impl Rng {
  fn next(mut self) -> u64 {
    self.state = self.state +% 0x9e3779b97f4a7c15
    var z = self.state
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb
    z ^ (z >> 31)
  }
}

fn fnv1a_u64(h: u64, x: u64) -> u64 = (h ^ x) *% FNV_PRIME

fn main() ! IO {
  var rng = Rng { state: 0x123456789abcdef0 }
  let chk = fnv1a_u64(FNV_OFFSET, rng.next())
  println(f"checksum={chk}")
}
```

---

## 3. Output & Bit-Exact Parity Contract

- On normal completion, both binaries exit with code `0` and emit a stdout line containing `checksum=<u64>` where `<u64>` is a base-10 unsigned 64-bit integer (`0..18446744073709551615`):
  - Canonical minimal form: `checksum=<u64>`
  - Extended form (also accepted by `run_suite500.py`): `RESULT <id>_<slug> checksum=<u64> ns=<u64>`
- **Strict bit-exact parity:** `checksum=<u64>` must be:
  1. Identical across every repeated run of the same binary (zero non-determinism), and
  2. Identical across **all three** compiled executables:
     - C17 Peak-LTO (`clang`)
     - Gödel checked (`godel build --release --no-cache`)
     - Gödel unchecked (`godel build --release --no-cache --unchecked`)
- **Floating-point determinism:** Neither C nor Gödel enables `-ffast-math` or unsafe FP reassociation. For workloads using transcendental `libm` calls whose last ULP can vary across platforms, quantize final FP summaries deterministically (e.g., scaled fixed-point rounding to `1e6` or `1e9`) before hashing into `checksum=<u64>`.

---

## 4. Strict Idiomatic Gödel 2.0 Contract (Machine-Checked)

Every `.gl` benchmark in `bench/suite500/` is required — and machine-checked by `run_suite500.py --check-idiom` (aliases `--lint-gate` / `--validate`) — to be **clean, idiomatic Gödel 2.0**:

1. **Zero formatting diffs:** `./bin/godel fmt --check <file.gl>` exits `0`.
2. **Zero lint warnings:** `./bin/godel lint --strict --idiom <file.gl>` exits `0` with `0` warnings.
3. **Interpolated output only (zero `print_str` / `eprint_str`):**
   - Always print via `std.format.{println}` with `f"..."` string interpolation (e.g., `println(f"checksum={chk}")` or `println(f"RESULT bNNNN_slug checksum={chk} ns={elapsed}")`).
   - **Forbidden:** `print_str`, `eprint_str`, `IO.print_str`, `IO.eprint_str`, manual `print_str`/`print_u64`/`print_nl` chains, and hand-rolled integer-to-decimal formatting helpers.
4. **Idiomatic Gödel 2.0 abstractions:**
   - Use `import std.seq.*` pipelines (`.fold`, `.fold2`, `.map`, `.filter`, `.filter_map`, `.any`, `.all`, `.count`, `.zip`, `.enumerate`, `.for_each`, `.sum`) wherever natural for reductions, queries, scans, filters, and transforms.
   - Use clean `struct` / `enum` data modeling with `impl` blocks and dot-method calls (`v.push(x)`, `s.len`, `rng.next()`, never free-function C-style pointer/parallel-array threading when a struct/method is cleaner).
   - Use `for x in xs` / `for i in 0..n` / `for i in 0..=n` loops — **never** C-style counter loops (`var i = 0; while i < n { ...; i += 1 }`). Reserve `while` strictly for genuinely non-counted iteration (convergence loops, queue drains, multi-cursor codecs, two-pointer merges).
   - Use selective imports (`.{...}`), `if let` / `while let` / `let..else`, `?.` / `?:`, `is`, and `deriving(...)` where appropriate.
5. **Verification & hygiene:**
   - Zero `! Div` effects, zero `axiom`, zero `sorry`.
   - Tight `//!` module doc summarizing the algorithm, scale, and checksum; zero ASCII banners or porting graffiti.

---

## 5. Exact Compiler Flags Contract

### C17 Reference (`clang`)

- **ARM64 (`aarch64` / `arm64`):**
  ```sh
  clang -O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer \
        -fno-math-errno -fno-trapping-math -DNDEBUG -std=c17 \
        -Wall -Wextra -Werror <src.c> -o <out> -lm
  ```
- **x86_64 (`x86_64` / `amd64`):**
  ```sh
  clang -O3 -march=native -mtune=native -flto -fomit-frame-pointer \
        -fno-math-errno -fno-trapping-math -DNDEBUG -std=c17 \
        -Wall -Wextra -Werror <src.c> -o <out> -lm
  ```
- **Zero warnings strictly enforced (`-Wall -Wextra -Werror`).**

### Gödel (`godel`)

- **Checked release:**
  ```sh
  godel build --release --no-cache <src.gl> -o <out_chk>
  ```
- **Unchecked release:**
  ```sh
  godel build --release --no-cache --unchecked <src.gl> -o <out_unchk>
  ```

---

## 6. Apples-to-Apples Fairness & IP Hygiene

- **Algorithmic equivalence:** Both `.c` and `.gl` must implement the same algorithm, data layout, problem scale, and iteration count. No hidden precomputation, no language-specific algorithmic shortcuts, and no compiler-benchmark hacks.
- **Public open-source provenance only:** Every benchmark must be a recognizable open-source, textbook, academic, or public industry algorithm. Proprietary datasets, internal codenames, and private system identifiers are strictly forbidden and rejected by `--validate-manifest` and `--check-idiom`.

---

## 7. Timing, Core Pinning & Miss Reporting

- **Physical non-HT core pinning:** On Linux, `run_suite500.py` inspects `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` intersected with `os.sched_getaffinity(0)` to select one logical CPU per physical core. Each parallel timing worker pins its child processes exclusively to its dedicated physical core via `taskset -c <core>` so no two workers contend on SMT siblings.
- **Interleaved execution:** After warmup (`--warmup 1` default), each benchmark runs `--runs 5` (default) measured iterations with a rotating variant permutation (`[clang, godel_chk, godel_unchk]` shifted by `r % k`) to cancel thermal, frequency, and OS scheduling drift.
- **Speedup ratios:**
  - `ratio_chk   = clang_median_ms / godel_chk_median_ms`
  - `ratio_unchk = clang_median_ms / godel_unchk_median_ms`
  - Values `>= 1.000x` indicate Gödel matches or beats Peak-LTO Clang.
  - Every benchmark with `ratio_chk < 1.000x` is classified as a **miss** and automatically listed **sorted worst-first** (ascending `ratio_chk`) in stdout, `--json-out`, and `--markdown-out`.

---

## 8. `domains.json` Schema

Top-level JSON object:

| Field | Type | Invariant |
|---|---|---|
| `schema_version` | `int` | `1` |
| `suite` | `string` | `"suite500"` |
| `total_domains` | `int` | `20` |
| `total_benchmarks` | `int` | `500` |
| `domains` | `array<Domain>` | Exactly 20 objects (`d01`..`d20`), each with `code`, `id`, `name`, `start_id`, `end_id`, `count` (summing to `500`), `summary` |
| `benchmarks` | `array<Benchmark>` | Exactly 500 objects (`b0001`..`b0500`), each with `id`, `domain`, `slug`, `title`, `description` (scale, algorithm, and `checksum=<u64>` specification) |
