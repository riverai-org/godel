// ch02_basics.typ — Chapter 2: Numbers, Text, Loops, and Compile-Time Tables
#import "style.typ": *

#chapter-opener(
  num: 2,
  part: "Part I · Afternoon Introduction: Foundations",
  title: "Numbers, Text, Loops, and Compile-Time Tables",
  subtitle: "Making integer overflow explicit, writing loops and constant-stack scanners, baking lookup tables with comptime, and formatting text with zero heap allocations.",
)

== 2.1 Machine Types and Explicit Overflow Modes

Every primitive type in Gödel maps straight to hardware registers without hidden boxing or object headers:
- *Integers:* Unsigned `u8`, `u16`, `u32`, `u64`, pointer-sized `usize`, and signed `i8`, `i16`, `i32`, `i64`, `isize`
  (with optional type suffixes such as `0u64`, `1usize`, `2.5f32`).
- *Floats, booleans, and text:* IEEE-754 `f32` and `f64` (plus half-precision `f16` and `bf16`), `bool`, Unicode scalar
  `char`, inline fixed arrays `[T; N]`, borrowed views `Slice<T>`, borrowed UTF-8 `str` (including raw `r"..."` and
  dedented multiline `"""..."""` literals), and owned heap UTF-8 `String` (`"hello".to_string()`).

String literals `"..."` are valid UTF-8 and coerce *at zero runtime cost* whenever a function expects `Slice<u8>`. You
never have to sprinkle `.as_bytes()` across checksums, protocol parsers, or binary framing code.

=== Three Arithmetic Modes: Say What Overflow Should Do

Having unsigned `0 - 1` quietly wrap around to `18_446_744_073_709_551_615` is wonderful inside a hash function and
career-defining when computing how many unread bytes remain in a network packet. Instead of changing what `+` means
between debug and release builds behind a compiler flag, Gödel gives each intent its own operator:

#book-table(
  columns: (auto, auto, 1.15fr, 1.15fr),
  headers: ("Mode", "Operators", "Behavior on Overflow", "Where It Shines"),
  [*Exact*], [`+  -  *  /  %`], [Traps immediately (or elides when proved safe)], [Lengths, indices, offsets, accounting],
  [*Wrapping*], [`+%  -%  *%`], [Wraps modulo $2^w$ (`+=%`, `-=%`, `*=%`)], [CRCs, hashes, ciphers, ring counters],
  [*Checked*], [`+?  -?  *?`], [Returns `T?` (`Some(v)` if in range, `None` if overflow)], [Parsing untrusted sizes or user input],
  [*Width cast*], [`as` / `.trunc`], [`x as u64` widens losslessly; `x.trunc(u8)` narrows], [Converting integer widths explicitly],
)

Notice `parse_u32_checked` in Listing 2: multiplying an untrusted decimal accumulator by 10 and adding the next digit via
`(acc *? 10)?` and `(shifted +? digit)?` rejects `"999999999999"` cleanly in two lines without risking wraparound. And
because `as` only widens (`u8` to `u32`), narrowing a wider integer always says `.trunc(u8)` (or wrapping `as%`) out loud.
Unlike Rust, `as` binds looser than arithmetic and bitwise operators: `a + t as usize` casts `a + t`, so `a + t as usize * 32`
means `((a + t) as usize) * 32`; to cast only `t`, write `a + (t as usize) * 32`. `godel lint` flags the unparenthesized
`a + t as usize * 32` as `warning[precedence]`, and `godel fmt` prints it as `((a + t) as usize) * 32`.

== 2.2 Loops, Inclusive Ranges (`..=`), `defer`, `@[loop]`, and `become` Tail Calls

Everyday iteration uses `for` and `while` loops over half-open ranges `0..n`, overflow-free inclusive ranges `lo..=hi`
(safe even right up to `253u8..=255u8`), slices, or pattern loops (`while let Some(x) = stack.pop`):

#snippet(```godel
var checksum: u32 = 0
for b in payload {
  checksum = checksum ^ (b as u32)
}
for code in 253u8..=255u8 {          // inclusive range, zero wraparound at u8.max
  checksum = checksum ^ (code as u32)
}
```)

Inside any block, `defer expr` schedules deterministic LIFO cleanup that runs automatically on normal exit, `break`,
`continue`, early `return`, or `?` propagation—eliminating duplicated teardown code across exit paths.

For recursive state machines and scanners, Gödel provides two explicit constant-stack guarantees:
- *Self-tail loops (`@[loop]`):* Placing `@[loop]` above `fn find_byte` (Listing 2) instructs the compiler to *reject*
  the function unless every self-recursive call sits in tail position, lowering it to a tight register jump loop with zero
  stack frames. Adding `decreases buf.len - i` proves termination.
- *Guaranteed zero-frame tail calls (`become f(args)`):* When a bytecode interpreter, parser, or protocol FSM dispatches
  across *mutually recursive* functions, writing `become next_state(arg1, arg2)` guarantees a hardware sibling tail jump
  (`b` on ARM64 / `jmp rel32` on `x86_64`) with zero stack growth across millions of transitions:

#snippet(```godel
fn state_a(n: u64, acc: u64) -> u64 decreases n {
  if n == 0u64 { return acc }
  become state_b(n - 1u64, acc +% n)   // guaranteed zero-frame jump (0 stack growth)
}
fn state_b(n: u64, acc: u64) -> u64 decreases n {
  if n == 0u64 { return acc }
  become state_a(n - 1u64, acc +% n)
}
```)

The compiler enforces `become` fail-closed at compile time: the target must be a direct function call in tail position,
no `defer` statements or owned local drops may remain active, and arguments/returns must fit portable register limits
(`<= 6` GP / `<= 8` FP argument registers).

== 2.3 Baking Lookup Tables Into the Binary With `comptime { ... }`

Protocols and codecs constantly rely on lookup tables—such as the 256-entry IEEE 802.3 CRC-32 polynomial table. Pasting
256 mysterious hex constants into a source file invites silent typos; computing the table on startup slows cold boot.

Wrapping any pure Gödel block in `comptime { ... }` executes that ordinary code *at compile time* and places the finished
array directly into the binary's read-only `.rodata` segment. The generator code stays ten readable lines, and runtime
table lookups cost a single indexed load.

== 2.4 Formatting Text—With Compile-Time Buffer Bounds

Format strings `f"..."` interpolate expressions in scope with checked format specifiers: alignment and width (`{body_len:>4}`),
zero-padded hex or binary (`{sum:#010x}`, `{flags:08b}`), float precision (`{ratio:.6}`), and debug views (`{sep:?}`).

Crucially, Gödel separates *zero-allocation sinks* from *heap string construction*:
- *Zero heap allocations:* `println(f"...")`, `eprintln(f"...")`, and stack buffers `ArrayBuf<u8, 64>` format directly in
  place. Even better, `hdr.write(f"len={body_len:>4} crc={sum:#010x}")` computes the *exact worst-case byte length of every
  placeholder at compile time*—if a format string could ever overflow the 64-byte stack buffer, compilation fails with a
  helpful error instead of silently truncating like C's `snprintf`.
- *Owned byte buffers (`! Alloc`):* Binding `let owned_tag = f"..."` allocates and returns an owned `Vec<u8>` buffer when
  you actually want a heap value to store or return.

#code-listing(
  file: "examples/ch02_basics.gl",
  title: "Compile-time CRC-32 table, checked digit parsing, @[loop] scan, and bounded stack formatting",
  status: "verified · canonical",
)
