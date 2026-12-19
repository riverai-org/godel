# Security Policy

Gödel's core promise is machine-checked safety, formal proof soundness (`0` global axioms), and verifiable constant-time machine code generation. We treat soundness bugs, constant-time audit bypasses, and cryptographic or parser vulnerabilities with the highest priority.

---

## Scope of Security & Soundness Reports

Please report vulnerabilities in any of the following areas privately:

1. **Formal Proof Soundness & Trusted Computing Base (`gkernel/`, `godelc/prove/`, `godel audit`):**
   - Any program that causes `godel prove` to verify a false proposition (`ensures`, `assert`, `theorem`, or implicit safety obligation).
   - Any bug in `gkernel/` (CIC type-checking, universe levels, inductive positivity/recursors, `vm.gl` WHNF reducer, or W^X `native_reflect.gl` certificate checker) that accepts an unsound derivation or undeclared axiom.
   - Any way to forge or bypass a `GPLUG01` proof-carrying native plugin certificate (`godel audit --verify-plugin`) or smuggle unallowed `@[extern_c]` FFI symbols past `godel audit --strict`.
2. **Constant-Time Verification (`@[constant_time]`, `--verify-ct`, `std/secret.gl`):**
   - Any secret-dependent control flow, secret-indexed memory access, or variable-time instruction (such as `udiv`/`sdiv`) in emitted machine code that escapes post-lowering Mach constant-time verification (`godel build --verify-ct`).
3. **Memory Safety, Bounds Elision & Stack Certification:**
   - Any out-of-bounds read/write, use-after-free, aliasing violation, or data race reachable in safe Gödel without `@[extern_c]` or `--unchecked`.
   - Any unsound elision of bounds/overflow traps in `godelc/lin/` or `godelc/codegen/`, or any under-estimation of worst-case stack usage by `@[max_stack(N)]` / `--max-stack`.
4. **Cryptography & Network Protocol Implementations (`std/`):**
   - Cryptographic weaknesses, timing side channels, signature/certificate validation bypasses, or remote parser DoS/memory bugs in `std/chacha20.gl`, `std/sha256.gl`, `std/blake3.gl`, `std/tls13.gl`, `std/x509.gl`, `std/quic/**`, `std/http/**`, and `std/protobuf.gl`.

---

## Reporting a Vulnerability

**Do not open a public GitHub issue for security or soundness vulnerabilities.**

Instead, use **GitHub Private Vulnerability Reporting** on this repository:

1. Navigate to the repository's **Security** tab.
2. Select **Advisories** → **Report a vulnerability**.

Please include:

- A minimal standalone `.gl` reproducer (or malformed wire/export input).
- The exact `godel --version` output, host OS/architecture, and target triple (`--target`).
- The exact command line invoked (`godel prove`, `godel build --verify-ct`, `godel audit`, etc.).
- Observed behavior vs. expected behavior (including `godel asm` or `--export-cic` output where relevant).

---

## Response & Coordinated Disclosure

- **Acknowledgment:** We aim to acknowledge new reports within **3 business days**.
- **Triage & Fix:** Confirmed soundness, constant-time, and security issues are prioritized ahead of feature work and paired with permanent regression tests (including `tests/soundness_regressions/` and `.lean4export` external CIC audit checks where applicable).
- **Disclosure:** We coordinate public disclosure and credit with the reporter once a fix has landed and fixed-point bootstrap verification (`Stage-2 == Stage-3`) is green.
