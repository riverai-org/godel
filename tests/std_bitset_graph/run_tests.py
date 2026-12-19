#!/usr/bin/env python3
"""Verification, e2e correctness, stress, and performance benchmark suite for
`std/bitset.gl`, `std/graph.gl`, and dogfooded `godelc/prove/cache.gl`.

Verifies:
  1. Static gates: 0 `! Div`, 0 `axiom`, 0 `sorry` across `std/bitset.gl`,
     `std/graph.gl`, and `godelc/prove/cache.gl`.
  2. Canonical formatting: `godel fmt --check`.
  3. Zero-warning lint: `godel lint --strict`.
  4. 100% formal verification: `godel prove --no-cache --strict-slow --slow-vc-ms 500`.
  5. Backward compatibility of existing `std.bitset` callers.
  6. Native e2e functional correctness & 100k-node stress tests:
     - `BitSet`: full API + randomized model checking against `Vec<bool>`, boundary sizes,
       `std.seq` pipelines, and `IdSet`.
     - `SparseSet`: full API + 500-round O(1) `clear()` stale-slot stress test + swap-remove
       + `as_slice()` / `IndexedSeq`.
     - `DiGraph` & `std.graph`: CSR `build`/`neighbors`/`reverse`, iterative Tarjan `scc`
       (including 100,000-node chain and 100,000-node cycle with zero stack overflow),
       Kahn `topo_sort` (DAG + verified simple directed cycle witness), iterative `rpo_order`
       (including 100,000-node chain), and Cooper-Harvey-Kennedy `dominators` + `dominates`
       (classic irreducible/loop/diamond CFG + unreachable blocks).
  7. Native microbenchmarks proving:
     - `SparseSet` (O(1) `clear()`) dramatically beats `Vec` zero-fill on repeated sparse queries,
     - `BitSet` (64-bit word-packed `|=`/`&=`/`&~`/POPCNT) dramatically beats `Vec<u8>` flag arrays.
"""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.environ.get("GODEL_BIN", os.path.join(ROOT, "bin", "godel"))
if not os.path.exists(GODEL) and os.path.exists("/tmp/godel_seed_ci"):
    GODEL = "/tmp/godel_seed_ci"

TARGET_FILES = [
    "std/bitset.gl",
    "std/graph.gl",
    "godelc/prove/cache.gl",
]


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())


def gate_static() -> bool:
    bad = []
    for rel in TARGET_FILES:
        path = os.path.join(ROOT, rel)
        code = strip_comments(open(path, "r", encoding="utf-8").read())
        for idx, line in enumerate(code.splitlines(), 1):
            if re.search(r"!\s*(\{[^}]*\bDiv\b|Div\b)", line):
                bad.append(f"{rel}:{idx}: unexpected ! Div")
            if re.match(r"^\s*axiom\b", line):
                bad.append(f"{rel}:{idx}: unexpected axiom")
            if re.search(r"\bsorry\b", line):
                bad.append(f"{rel}:{idx}: unexpected sorry")
    if bad:
        print("[FAIL] static scan:")
        for b in bad:
            print(" ", b)
        return False
    print(f"[1/6] 0 ! Div, 0 axioms, 0 sorry in {', '.join(TARGET_FILES)}: PASS")

    r_fmt = run([GODEL, "fmt", "--check", *TARGET_FILES])
    if r_fmt.returncode != 0:
        print("[FAIL] godel fmt --check")
        print(r_fmt.stdout + r_fmt.stderr)
        return False
    print("[2/6] godel fmt --check: PASS")

    r_lint = run([GODEL, "lint", "--strict", *TARGET_FILES])
    if r_lint.returncode != 0:
        print("[FAIL] godel lint --strict")
        print(r_lint.stdout + r_lint.stderr)
        return False
    print("[3/6] godel lint --strict: PASS")

    r_prove = run(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            *TARGET_FILES,
        ]
    )
    if r_prove.returncode != 0:
        print("[FAIL] godel prove --no-cache --strict-slow --slow-vc-ms 500")
        print(r_prove.stdout + r_prove.stderr)
        return False
    summary_lines = [ln for ln in (r_prove.stdout + r_prove.stderr).splitlines() if ln.strip()]
    print(f"[4/6] godel prove (--no-cache --strict-slow --slow-vc-ms 500): PASS ({summary_lines[-1]})")

    r_compat = run([GODEL, "check", "tests/stdlib/bitdeque_model.gl", "bench/lib/godel/bitset.gl"])
    if r_compat.returncode != 0:
        print("[FAIL] existing std.bitset caller compatibility check")
        print(r_compat.stdout + r_compat.stderr)
        return False
    print("[5/6] Existing std.bitset callers compatibility check: PASS")
    return True


E2E_AND_BENCH_SRC = r"""module test_std_bitset_graph
import std.io
import std.vec
import std.slice
import std.seq
import std.sync
import std.bitset
import std.graph

fn check(cond: bool, msg: str) -> Unit ! IO {
  if not cond {
    print_str("FAIL: ")
    print_str(msg)
    print_nl()
    exit(1)
  }
}

fn print_kv(key: str, val: u64) -> Unit ! IO {
  print_str(key)
  print_str("=")
  print_u64(val)
  print_nl()
}

fn lcg(x: u64) -> u64 = x *% 6364136223846793005 +% 1442695040888963407

fn test_bitset_full() -> Unit ! {IO, Alloc} {
  // Boundary sizes: 0, 1, 63, 64, 65, 127, 128, 129, 300
  let b0 = BitSet.new(0)
  check(BitSet.cap(b0) == 0 and BitSet.nbits(b0) == 0, "b0 cap")
  check(BitSet.is_empty(b0), "b0 empty")
  check(BitSet.count_ones(b0) == 0, "b0 count_ones")
  check(BitSet.first_one(b0) == None, "b0 first_one")
  check(not BitSet.test(b0, 0), "b0 test 0")

  let n: usize = 300
  var a = BitSet.new(n)
  var b = BitSet.new(n)
  var ref_a: Vec<bool> = Vec.filled(n, false)
  var ref_b: Vec<bool> = Vec.filled(n, false)
  var rng: u64 = 0x123456789abcdef1

  // 400 randomized steps checking exact model parity
  for step in 0..400 {
    rng = lcg(rng)
    let i = ((rng >> 32) % (n as u64)) as usize
    let op = (rng >> 16) % 10
    if op < 3 {
      let prev = BitSet.test_and_set(&a, i)
      check(prev == ref_a[i], "BitSet.test_and_set prev")
      ref_a[i] = true
      check(BitSet.test(a, i), "BitSet.test after test_and_set")
    } else if op < 5 {
      BitSet.set(&b, i)
      ref_b[i] = true
      check(BitSet.contains(b, i), "BitSet.contains after set")
    } else if op < 7 {
      BitSet.clear_bit(&a, i)
      ref_a[i] = false
      check(not BitSet.test(a, i), "BitSet.test after clear_bit")
    } else if op == 7 {
      let _ch = BitSet.union_with(&a, b)
      for k in 0..n { ref_a[k] = ref_a[k] or ref_b[k] }
    } else if op == 8 {
      let _ch = BitSet.intersect_with(&a, b)
      for k in 0..n { ref_a[k] = ref_a[k] and ref_b[k] }
    } else {
      let _ch = BitSet.diff_with(&a, b)
      for k in 0..n { ref_a[k] = ref_a[k] and not ref_b[k] }
    }
    // Check every bit, count_ones, is_empty, first_one, to_vec, for_each_one, std.seq sum
    var ref_cnt: usize = 0
    var ref_first: usize? = None
    var ref_sum: usize = 0
    for k in 0..n {
      check(BitSet.test(a, k) == ref_a[k], "BitSet model parity")
      if ref_a[k] {
        ref_cnt += 1
        ref_sum = ref_sum +% k
        match ref_first {
          None => { ref_first = Some(k) }
          Some(_) => ()
        }
      }
    }
    check(BitSet.count_ones(a) == ref_cnt, "BitSet.count_ones parity")
    check(BitSet.is_empty(a) == (ref_cnt == 0), "BitSet.is_empty parity")
    check(BitSet.first_one(a) == ref_first, "BitSet.first_one parity")
    let vec_a = BitSet.to_vec(a)
    check(vec_a.len == ref_cnt, "BitSet.to_vec len")
    let seq_sum: usize = a.sum()
    check(seq_sum == ref_sum, "BitSet Seq.sum parity")
    if step % 97 == 0 {
      BitSet.clear_all(&a)
      for k in 0..n { ref_a[k] = false }
      check(BitSet.is_empty(a) and BitSet.count_ones(a) == 0, "BitSet.clear_all")
    }
  }

  // Test grow across word boundary (65 -> 200)
  var g = BitSet.new(65)
  BitSet.set(&g, 0)
  BitSet.set(&g, 63)
  BitSet.set(&g, 64)
  BitSet.grow(&g, 200)
  check(BitSet.cap(g) == 200, "BitSet.grow cap")
  check(BitSet.test(g, 0) and BitSet.test(g, 63) and BitSet.test(g, 64), "BitSet.grow preserves bits")
  check(not BitSet.test(g, 65) and not BitSet.test(g, 199), "BitSet.grow zero tail")
  BitSet.set(&g, 199)
  check(BitSet.count_ones(g) == 4, "BitSet.grow set new bit")

  // Test for_each_one
  var fe_sum: usize = 0
  BitSet.for_each_one(g, k => { fe_sum = fe_sum +% k })
  check(fe_sum == 0 + 63 + 64 + 199, "BitSet.for_each_one sum")
  ()
}

fn test_sparseset_full() -> Unit ! {IO, Alloc} {
  let cap: usize = 512
  var ss = SparseSet.new(cap)
  var ref_s: Vec<bool> = Vec.filled(cap, false)
  var ref_cnt: usize = 0
  var rng: u64 = 0xfeedfacecafebeef

  check(SparseSet.is_empty(ss) and SparseSet.len(ss) == 0 and SparseSet.cap(ss) == cap, "SparseSet.new")

  // 500 rounds including frequent O(1) clear() to stress stale sparse/dense slots!
  for round in 0..500 {
    for _ in 0..25 {
      rng = lcg(rng)
      let x = ((rng >> 32) % (cap as u64)) as usize
      let op = (rng >> 20) % 5
      if op < 3 {
        let added = SparseSet.insert(&ss, x)
        check(added == (not ref_s[x]), "SparseSet.insert return")
        if not ref_s[x] {
          ref_s[x] = true
          ref_cnt += 1
        }
      } else if op == 3 {
        let prev = SparseSet.test_and_set(&ss, x)
        check(prev == ref_s[x], "SparseSet.test_and_set return")
        if not ref_s[x] {
          ref_s[x] = true
          ref_cnt += 1
        }
      } else {
        let rem = SparseSet.remove(&ss, x)
        check(rem == ref_s[x], "SparseSet.remove return")
        if ref_s[x] {
          ref_s[x] = false
          ref_cnt -= 1
        }
      }
      check(SparseSet.len(ss) == ref_cnt, "SparseSet.len parity")
      check(SparseSet.contains(ss, x) == ref_s[x], "SparseSet.contains x")
    }
    // Verify full membership + as_slice uniqueness + IndexedSeq sum
    let sl = SparseSet.as_slice(ss)
    check(sl.len == ref_cnt, "SparseSet.as_slice len")
    var slice_sum: u64 = 0
    for p in 0..sl.len {
      let elem = sl[p] as usize
      check(elem < cap and ref_s[elem], "SparseSet.as_slice elem valid")
      slice_sum = slice_sum +% (elem as u64)
    }
    var ref_sum: u64 = 0
    for x in 0..cap {
      check(SparseSet.contains(ss, x) == ref_s[x], "SparseSet full contains parity")
      if ref_s[x] { ref_sum = ref_sum +% (x as u64) }
    }
    check(slice_sum == ref_sum, "SparseSet.as_slice sum parity")
    let seq_sum: u64 = ss.map(v => v as u64).sum()
    check(seq_sum == ref_sum, "SparseSet IndexedSeq sum parity")

    // O(1) clear every round!
    SparseSet.clear(&ss)
    for x in 0..cap { ref_s[x] = false }
    ref_cnt = 0
    check(SparseSet.is_empty(ss) and SparseSet.len(ss) == 0, "SparseSet.clear empty")
    if round % 50 == 0 {
      for x in 0..cap {
        check(not SparseSet.contains(ss, x), "SparseSet.clear zero false positives")
      }
    }
  }
  ()
}

fn test_graph_scc_and_topo() -> Unit ! {IO, Alloc} {
  // 1. Multi-SCC graph:
  //    SCC A = {0, 1, 2} (cycle 0->1->2->0)
  //    SCC B = {3, 4} (cycle 3->4->3)
  //    SCC C = {5} (self-loop 5->5)
  //    SCC D = {6} (sink)
  //    Cross edges: 0->3, 2->5, 4->6, 5->6
  var gb = DiGraph.new(7)
  DiGraph.add_edge(&gb, 0, 1)
  DiGraph.add_edge(&gb, 1, 2)
  DiGraph.add_edge(&gb, 2, 0)
  DiGraph.add_edge(&gb, 0, 3)
  DiGraph.add_edge(&gb, 3, 4)
  DiGraph.add_edge(&gb, 4, 3)
  DiGraph.add_edge(&gb, 2, 5)
  DiGraph.add_edge(&gb, 5, 5)
  DiGraph.add_edge(&gb, 4, 6)
  DiGraph.add_edge(&gb, 5, 6)
  let g = DiGraph.build(gb)
  check(DiGraph.num_nodes(g) == 7 and DiGraph.num_edges(g) == 10, "DiGraph sizes")
  check(DiGraph.neighbors(g, 0).len == 2, "DiGraph neighbors(0) len")

  let sr = scc(g)
  check(sr.num_comps == 4, "SCC count == 4")
  check(sr.comp_id[0] == sr.comp_id[1] and sr.comp_id[1] == sr.comp_id[2], "SCC A grouped")
  check(sr.comp_id[3] == sr.comp_id[4], "SCC B grouped")
  check(sr.comp_id[0] != sr.comp_id[3] and sr.comp_id[3] != sr.comp_id[5] and sr.comp_id[5] != sr.comp_id[6], "SCCs distinct")
  check(scc_is_reverse_topo(g, sr), "SCC reverse-topological order")
  check(sr.comp_id[6] < sr.comp_id[4] and sr.comp_id[6] < sr.comp_id[5], "Sink emitted first")
  check(sr.comp_id[3] < sr.comp_id[0] and sr.comp_id[5] < sr.comp_id[0], "Deps before dependents")

  // Cyclic graph -> topo_sort must return a verified cycle witness!
  match topo_sort(g) {
    Ok(_) => check(false, "cyclic graph should not topo_sort Ok")
    Err(cyc) => check(is_valid_cycle(g, cyc[..]), "topo_sort cycle witness valid")
  }

  // 2. Complex DAG -> topo_sort must return a valid topological order
  var dag_b = DiGraph.new(8)
  DiGraph.add_edge(&dag_b, 0, 2)
  DiGraph.add_edge(&dag_b, 0, 3)
  DiGraph.add_edge(&dag_b, 1, 3)
  DiGraph.add_edge(&dag_b, 2, 4)
  DiGraph.add_edge(&dag_b, 3, 4)
  DiGraph.add_edge(&dag_b, 3, 5)
  DiGraph.add_edge(&dag_b, 4, 6)
  DiGraph.add_edge(&dag_b, 5, 6)
  DiGraph.add_edge(&dag_b, 6, 7)
  let dag = DiGraph.build(dag_b)
  match topo_sort(dag) {
    Ok(ord) => check(is_valid_topo_order(dag, ord[..]), "DAG topo_sort valid")
    Err(_) => check(false, "DAG should topo_sort Ok")
  }

  // 3. Buried 4-cycle inside larger graph with entry source and exit sink
  var cb = DiGraph.new(7)
  DiGraph.add_edge(&cb, 0, 1)
  DiGraph.add_edge(&cb, 1, 2)
  DiGraph.add_edge(&cb, 2, 3)
  DiGraph.add_edge(&cb, 3, 4)
  DiGraph.add_edge(&cb, 4, 1)
  DiGraph.add_edge(&cb, 3, 5)
  DiGraph.add_edge(&cb, 5, 6)
  let cg = DiGraph.build(cb)
  match topo_sort(cg) {
    Ok(_) => check(false, "buried 4-cycle should return Err")
    Err(cyc) => {
      check(cyc.len == 4, "buried cycle witness length == 4")
      check(is_valid_cycle(cg, cyc[..]), "buried 4-cycle witness valid")
    }
  }
  ()
}

fn test_graph_rpo_and_dominators() -> Unit ! {IO, Alloc} {
  // Classic CFG with entry=0, diamond (0->1, 0->2, 1->3, 2->3), loop (3->4->5->3, 4->6),
  // back-edge to 1 (5->1), and unreachable island (7->8->7).
  var gb = DiGraph.new(9)
  DiGraph.add_edge(&gb, 0, 1)
  DiGraph.add_edge(&gb, 0, 2)
  DiGraph.add_edge(&gb, 1, 3)
  DiGraph.add_edge(&gb, 2, 3)
  DiGraph.add_edge(&gb, 3, 4)
  DiGraph.add_edge(&gb, 4, 5)
  DiGraph.add_edge(&gb, 5, 3)
  DiGraph.add_edge(&gb, 5, 1)
  DiGraph.add_edge(&gb, 4, 6)
  DiGraph.add_edge(&gb, 7, 8)
  DiGraph.add_edge(&gb, 8, 7)
  let g = DiGraph.build(gb)

  let (rpo, rpo_num) = rpo_order(g, 0)
  check(rpo.len == 7, "RPO visits 7 reachable nodes")
  check(rpo[0] == 0 and rpo_num[0] == 0, "RPO entry is 0")
  check(rpo_num[7] == RPO_UNREACHABLE and rpo_num[8] == RPO_UNREACHABLE, "RPO unreachable sentinel")
  for i in 0..rpo.len {
    check((rpo_num[rpo[i]] as usize) == i, "RPO bijection")
  }

  let idom = dominators(g, 0)
  check(idom.len == 9, "idom len == 9")
  check(idom[0] == 0, "idom[0] == 0")
  check(idom[1] == 0, "idom[1] == 0")
  check(idom[2] == 0, "idom[2] == 0")
  check(idom[3] == 0, "idom[3] == 0")
  check(idom[4] == 3, "idom[4] == 3")
  check(idom[5] == 4, "idom[5] == 4")
  check(idom[6] == 4, "idom[6] == 4")
  check(idom[7] == DOM_NONE and idom[8] == DOM_NONE, "idom unreachable == DOM_NONE")

  check(dominates(idom[..], 0, 6), "0 dom 6")
  check(dominates(idom[..], 3, 6), "3 dom 6")
  check(dominates(idom[..], 4, 6), "4 dom 6")
  check(dominates(idom[..], 4, 5), "4 dom 5")
  check(not dominates(idom[..], 1, 3), "1 !dom 3")
  check(not dominates(idom[..], 2, 3), "2 !dom 3")
  check(not dominates(idom[..], 5, 6), "5 !dom 6")
  check(not dominates(idom[..], 0, 7), "0 !dom unreachable 7")
  check(not dominates(idom[..], 7, 7), "unreachable 7 !dom 7")
  for b in 0..9 {
    check(verify_dominates_laws(idom[..], b), "verify_dominates_laws")
  }
  ()
}

fn test_graph_100k_stress() -> Unit ! {IO, Alloc} {
  let n: usize = 100000
  // 100,000-node directed chain: 0 -> 1 -> ... -> 99999 (would blow any recursive DFS stack!)
  var cb = DiGraph.new(n)
  for u in 0..(n - 1) {
    DiGraph.add_edge(&cb, u, u + 1)
  }
  let chain = DiGraph.build(cb)

  let t0 = clock_ns()
  let sr_chain = scc(chain)
  let t1 = clock_ns()
  check(sr_chain.num_comps == n, "100k chain has 100k singleton SCCs")
  check(sr_chain.comp_id[n - 1] == 0 and sr_chain.comp_id[0] == n - 1, "100k chain reverse-topo SCC order")
  check(scc_is_reverse_topo(chain, sr_chain), "100k chain scc_is_reverse_topo")

  let t2 = clock_ns()
  let (rpo, rpo_num) = rpo_order(chain, 0)
  let t3 = clock_ns()
  check(rpo.len == n and rpo[0] == 0 and rpo[n - 1] == n - 1, "100k chain RPO")
  check(rpo_num[n - 1] == ((n - 1) as% u32), "100k chain rpo_num")

  let t4 = clock_ns()
  let idom = dominators(chain, 0)
  let t5 = clock_ns()
  check(idom[0] == 0 and idom[1] == 0 and idom[n - 1] == n - 2, "100k chain idom")

  // 100,000-node giant cycle: 0 -> 1 -> ... -> 99999 -> 0
  DiGraph.add_edge(&cb, n - 1, 0)
  let cyc_g = DiGraph.build(cb)
  let sr_cyc = scc(cyc_g)
  check(sr_cyc.num_comps == 1 and sr_cyc.comps[0].len == n, "100k giant cycle -> 1 SCC of 100k")

  print_kv("graph_100k_scc_us", (t1 -% t0) / 1000)
  print_kv("graph_100k_rpo_us", (t3 -% t2) / 1000)
  print_kv("graph_100k_dom_us", (t5 -% t4) / 1000)
  ()
}

fn bench_sparseset_vs_vec_filled() -> Unit ! {IO, Alloc} {
  let n: usize = 65536
  let queries: usize = 4000
  let k_per_q: usize = 16

  // 1. SparseSet (O(1) clear, zero memset!)
  var ss = SparseSet.new(n)
  var rng1: u64 = 0xabcdef0123456789
  var acc_ss: u64 = 0
  let t0 = clock_ns()
  for _ in 0..queries {
    SparseSet.clear(&ss)
    for _ in 0..k_per_q {
      rng1 = lcg(rng1)
      let x = ((rng1 >> 32) % (n as u64)) as usize
      let _a = SparseSet.insert(&ss, x)
    }
    let sl = SparseSet.as_slice(ss)
    acc_ss = acc_ss +% sl.map(v => v as u64).sum()
  }
  let t1 = clock_ns()
  let ns_ss = t1 -% t0

  // 2. Hand-rolled Vec.filled(n, 0) per query (the old godelc pattern!)
  var rng2: u64 = 0xabcdef0123456789
  var acc_vec: u64 = 0
  let t2 = clock_ns()
  for _ in 0..queries {
    var flags: Vec<u8> = Vec.filled(n, 0)
    for _ in 0..k_per_q {
      rng2 = lcg(rng2)
      let x = ((rng2 >> 32) % (n as u64)) as usize
      flags[x] = 1
    }
    for j in 0..n {
      if flags[j] != 0 { acc_vec = acc_vec +% (j as u64) }
    }
  }
  let t3 = clock_ns()
  let ns_vec = t3 -% t2

  check(acc_ss == acc_vec, "SparseSet vs Vec.filled benchmark checksum parity")
  let speedup_x10 = if ns_ss > 0 { (ns_vec *% 10) / ns_ss } else { 9999 }
  print_kv("bench_sparseset_us", ns_ss / 1000)
  print_kv("bench_vec_filled_us", ns_vec / 1000)
  print_kv("bench_sparseset_speedup_x10", speedup_x10)
  check(ns_ss *% 10 < ns_vec, "SparseSet must be >10x faster than Vec.filled(n, 0)")
  ()
}

fn bench_bitset_vs_u8_flags() -> Unit ! {IO, Alloc} {
  let n: usize = 8192
  let iters: usize = 10000

  var ba = BitSet.new(n)
  var bb = BitSet.new(n)
  var bc = BitSet.new(n)
  var fa: Vec<u8> = Vec.filled(n, 0)
  var fb: Vec<u8> = Vec.filled(n, 0)
  var fc: Vec<u8> = Vec.filled(n, 0)
  var rng: u64 = 0x55aa55aa11223344
  for _ in 0..2000 {
    rng = lcg(rng)
    let x = ((rng >> 32) % (n as u64)) as usize
    BitSet.set(&ba, x)
    fa[x] = 1
    rng = lcg(rng)
    let y = ((rng >> 32) % (n as u64)) as usize
    BitSet.set(&bb, y)
    fb[y] = 1
    rng = lcg(rng)
    let z = ((rng >> 32) % (n as u64)) as usize
    BitSet.set(&bc, z)
    fc[z] = 1
  }

  // 1. Word-packed BitSet dataflow loop
  var acc_bs: u64 = 0
  let t0 = clock_ns()
  for it in 0..iters {
    let _u = BitSet.union_with(&ba, bb)
    let _d = BitSet.diff_with(&ba, bc)
    acc_bs = acc_bs +% (BitSet.count_ones(ba) as u64)
    if it % 2 == 0 {
      BitSet.set(&ba, it % n)
    } else {
      BitSet.clear_bit(&ba, it % n)
    }
  }
  let t1 = clock_ns()
  let ns_bs = t1 -% t0

  // 2. Byte-array Vec<u8> dataflow loop
  var acc_u8: u64 = 0
  let t2 = clock_ns()
  for it in 0..iters {
    for k in 0..n {
      fa[k] = fa[k] | fb[k]
    }
    for k in 0..n {
      fa[k] = fa[k] & (fc[k] ^ 1)
    }
    var cnt: u64 = 0
    for k in 0..n {
      cnt = cnt +% (fa[k] as u64)
    }
    acc_u8 = acc_u8 +% cnt
    if it % 2 == 0 {
      fa[it % n] = 1
    } else {
      fa[it % n] = 0
    }
  }
  let t3 = clock_ns()
  let ns_u8 = t3 -% t2

  check(acc_bs == acc_u8, "BitSet vs Vec<u8> dataflow checksum parity")
  let speedup_x10 = if ns_bs > 0 { (ns_u8 *% 10) / ns_bs } else { 9999 }
  print_kv("bench_bitset_us", ns_bs / 1000)
  print_kv("bench_u8_flags_us", ns_u8 / 1000)
  print_kv("bench_bitset_speedup_x10", speedup_x10)
  check(ns_bs *% 5 < ns_u8, "BitSet must be >5x faster than Vec<u8> flag loops")
  ()
}

fn main() -> Unit ! {IO, Alloc} {
  test_bitset_full()
  test_sparseset_full()
  test_graph_scc_and_topo()
  test_graph_rpo_and_dominators()
  test_graph_100k_stress()
  bench_sparseset_vs_vec_filled()
  bench_bitset_vs_u8_flags()
  print_str("ALL_STD_BITSET_GRAPH_TESTS_PASS\n")
}
"""


def gate_e2e_and_bench() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "test_std_bitset_graph.gl")
        bin_path = os.path.join(td, "test_std_bitset_graph")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(E2E_AND_BENCH_SRC)
        r_build = run([GODEL, "build", "--no-cache", "-o", bin_path, src_path])
        if r_build.returncode != 0:
            print("[FAIL] failed to build native e2e/bench test:")
            print(r_build.stdout + r_build.stderr)
            return False
        r_run = run([bin_path])
        if r_run.returncode != 0 or "ALL_STD_BITSET_GRAPH_TESTS_PASS" not in r_run.stdout:
            print(f"[FAIL] native e2e/bench failed (rc={r_run.returncode}):")
            print(r_run.stdout + r_run.stderr)
            return False
        print("[6/6] Native e2e correctness, 100k-node stress, & microbenchmarks: PASS")
        for ln in r_run.stdout.strip().splitlines():
            if ln != "ALL_STD_BITSET_GRAPH_TESTS_PASS":
                print(f"      {ln}")
        return True


def main() -> int:
    print(f"Running std.bitset + std.graph suite with {GODEL}")
    if not gate_static():
        return 1
    if not gate_e2e_and_bench():
        return 1
    print("\nALL GATES PASSED (std.bitset + std.graph + godelc/prove/cache.gl)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
