# Suite500 — 500-Program Public Benchmark Suite (`bench/suite500/`)

A public, self-contained, 500-program CPU benchmark suite (`b0001`..`b0500`) spanning **20 engineering and scientific domains**, pairing **idiomatic Gödel 2.0** (`godel build --release --no-cache` checked and `--unchecked`) 1:1 against **Peak-LTO C17** (`clang -O3 -mcpu=native`/`-march=native -flto -Wall -Wextra -Werror`) with strict bit-exact `checksum=<u64>` verification.

Every benchmark is a recognizable open-source, textbook, academic, or industry algorithm with zero external data files, deterministic `SplitMix64` input synthesis, and zero proprietary data or internal identifiers.

---

## Domain Catalog (`domains.json`)

| Code | Domain Directory | IDs | Count | Coverage |
|---|---|---|---:|---|
| `d01` | `d01_open_classics` | `b0001..b0025` | 25 | CLBG, TechEmpower, open diverse algorithms, SciMark2 / PolyBench / CoreMark / STREAM / Raybench / Dhrystone |
| `d02` | `d02_databases_storage` | `b0026..b0051` | 26 | B+Tree, LSM compaction, ART, Roaring bitmaps, PAX/Parquet, hash/merge joins, HLL++, Xor filters, WAL, and query operators |
| `d03` | `d03_compression_coding` | `b0052..b0075` | 24 | LZ77/LZ4/Snappy/Deflate, 4-way rANS, tANS/FSE, BWT+MTF+RLE, arithmetic/PPM, StreamVByte, PForDelta, Gorilla, Reed-Solomon, FastCDC |
| `d04` | `d04_crypto_hashing_pqc` | `b0076..b0092` | 17 | SHA-2/SHA-3/BLAKE2/BLAKE3, ChaCha20-Poly1305, AES/GHASH, X25519/Ed25519/secp256k1/P-256, ML-KEM/ML-DSA/Falcon NTT, Argon2, CRC32C, XXH3 |
| `d05` | `d05_parsers_web_text` | `b0093..b0123` | 31 | JSON DOM/SAX, CSV/TOML/YAML, Protobuf/MsgPack/CBOR/RESP3, HTTP/HPACK/URL, CommonMark/HTML5/XML/CSS, Base64/58/Bech32, UTF-8, diffs, Aho-Corasick |
| `d06` | `d06_compilers_pl_vms` | `b0124..b0148` | 25 | Stack/register/WASM VMs, Algorithm W, Lengauer-Tarjan + SSA, SCCP/GVN, Chaitin-Briggs & linear-scan RA, Datalog, Earley/LALR, GC sims |
| `d07` | `d07_graphs_routing` | `b0149..b0176` | 28 | Dijkstra d-heap, Dial, Contraction Hierarchies, Dinic, Push-Relabel, Hopcroft-Karp, Hungarian, Tarjan SCC, Louvain, PageRank, Brandes, VF2 |
| `d08` | `d08_sat_smt_discrete_opt` | `b0177..b0197` | 21 | CDCL/WalkSAT/Horn/2-SAT, DPLL(T)/EUF/BV SMT, AC-3/MAC CSP, Dancing Links, Knapsack, LK TSP, Simplex LP, min-cost flow, ROBDD, scheduling |
| `d09` | `d09_scientific_linalg_pde` | `b0198..b0220` | 23 | Blocked DGEMM/SGEMM, LU/QR/SVD, CG/GMRES/BiCGSTAB, Multigrid, 3D stencils, Crank-Nicolson, RK45, LJ MD, Barnes-Hut, LBM D2Q9, shallow-water |
| `d10` | `d10_dsp_audio_image_cv` | `b0221..b0243` | 23 | Radix-2/4/Bluestein FFT, DCT/wavelets, Biquad IIR, overlap-add FIR, STFT/MFCC/DTW, Bilateral, Canny, Harris/FAST/ORB, SLIC, CCL, optical flow, QOI |
| `d11` | `d11_graphics_geometry_physics` | `b0244..b0274` | 31 | SAH BVH raycasting, path tracing, SDF raymarching, tile rasterizer, Loop/Catmull-Clark, QEM simplify, Marching Cubes, Delaunay/Voronoi, GJK/EPA, rigid-body, PBD cloth |
| `d12` | `d12_bioinformatics_chem` | `b0275..b0296` | 22 | Smith-Waterman Gotoh, Needleman-Wunsch, WFA, FM-index, minimizers, De Bruijn assembly, Profile/Pair HMMs, Nussinov RNA, phylogeny, SMILES/ECFP4, Kabsch |
| `d13` | `d13_classical_ml_stats_or` | `b0297..b0325` | 29 | Histogram GBDT, CART/Random Forest, K-Means++ Elkan, DBSCAN, IVF-PQ, L-BFGS, Pegasos SVM, ALS, Kalman/EKF/UKF/Particle, HMM, Nelder-Mead, CMA-ES, TDigest |
| `d14` | `d14_open_tensor_nlp_kernels` | `b0326..b0349` | 24 | Textbook MHA/GQA/online-softmax attention, RoPE, RMSNorm/LayerNorm, SwiGLU, Conv2D/Winograd, INT8/INT4 GEMV, BPE/WordPiece/Unigram, beam/top-p, CTC, AdamW |
| `d15` | `d15_networking_dist_sys` | `b0350..b0373` | 24 | Jump/Kademlia, GCRA, timing wheels, Raft/Paxos/PBFT, CRDTs, Vector/HLC clocks, TCP CUBIC/BBR, IPv4/IPv6 LPM, BPF ACL, DNS/QUIC/HTTP2, HDRHistogram |
| `d16` | `d16_os_allocators_fs` | `b0374..b0400` | 27 | TLSF/Buddy/Slab/Arena allocators, Clock-Pro/ARC/W-TinyLFU, CFS/EEVDF/EDF schedulers, virtio/io_uring, extent trees, Tar/CPIO/ELF64/DWARF, journal replay |
| `d17` | `d17_quant_finance_econ` | `b0401..b0426` | 26 | Limit order books, Black-Scholes/Greeks, binomial/trinomial/PDE/LSM/Heston pricing, yield-curve bootstrap, VaR/CVaR, Markowitz/Kelly, matching, VCG |
| `d18` | `d18_search_ir_nlp` | `b0427..b0450` | 24 | Elias-Fano, SA-IS/LCP, Wavelet trees, MinHash/SimHash/Winnowing, Porter2, BK-tree/SymSpell, TF-IDF, DAT/FST, positional phrase search |
| `d19` | `d19_robotics_gis_control` | `b0451..b0476` | 26 | Kepler/SGP4 orbits, WGS84 Vincenty, R-tree/R*-tree/Quadtree/Octree, Geohash/H3/S2, Madgwick/Mahony IMU, LQR/MPC, RRT*/Hybrid-A*, voxel DDA/OctoMap, ICP/SLAM |
| `d20` | `d20_number_theory_sim_games` | `b0477..b0500` | 24 | 2048b Karatsuba/Montgomery, Miller-Rabin/Pollard-Rho, Wheel-30 sieve, CRT/NTT/Berlekamp-Massey, symbolic diff, chess perft, Rubik IDA*, Go/Othello, queueing, Life, SIR SSA |

---

## Quick Start

### 1. Validate the 500-Program Manifest & Check On-Disk Coverage
```sh
python3 bench/suite500/run_suite500.py --validate-manifest
```

### 2. Enforce Strict Idiomatic Gödel 2.0 Gate
Checks `godel fmt --check` (0 diffs), `godel lint --strict --idiom` (0 warnings), zero `print_str`/`eprint_str` (interpolated `println(f"...")` only), zero `! Div`/`axiom`/`sorry`, and IP hygiene:
```sh
python3 bench/suite500/run_suite500.py --check-idiom --domain d01
python3 bench/suite500/run_suite500.py --check-idiom --domain d01..d20 --jobs 32
```

### 3. Run Benchmarks (Parallel Compile + Core-Pinned Interleaved Timing)
```sh
# Single domain, 5 interleaved runs per program across non-HT physical cores:
python3 bench/suite500/run_suite500.py --domain d01 --jobs 16 --runs 5

# Substring / regex filter:
python3 bench/suite500/run_suite500.py --filter "nbody|spectral|fft" --runs 5

# Full 500-program sweep with JSON & Markdown scoreboards (misses sorted worst-first):
python3 bench/suite500/run_suite500.py \
  --domain d01..d20 \
  --jobs 32 \
  --runs 5 \
  --json-out bench/suite500/results_suite500.json \
  --markdown-out bench/suite500/results_suite500.md
```

---

## Strict Quality & Fairness Standards

See [`SCHEMA.md`](SCHEMA.md) for the complete specification:

- **Idiomatic Gödel 2.0 only:** `godel fmt --check`, `godel lint --strict --idiom`, `println(f"checksum={chk}")` (zero `print_str`/`eprint_str` or manual decimal formatters), `std.seq.*` pipelines, `struct`/`enum` + `impl` dot-methods, and `for` range/element loops.
- **Zero-warning C17 Peak-LTO baseline:** `-O3 -mcpu=native` (ARM64) / `-march=native` (`x86_64`) `-mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -std=c17 -Wall -Wextra -Werror -lm`.
- **Bit-exact verification:** Every benchmark asserts identical `checksum=<u64>` across every run of `clang`, `godel build --release --no-cache`, and `godel build --release --no-cache --unchecked`.
- **Worst-first miss tracking:** Every benchmark with `ratio_chk = clang_ms / godel_chk_ms < 1.000x` is automatically surfaced and ranked worst-first in console, JSON, and Markdown outputs.
