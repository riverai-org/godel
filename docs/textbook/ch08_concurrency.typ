// ch08_concurrency.typ — Chapter 8: Zero-Color Concurrency and Deterministic Chaos
#import "style.typ": *

#chapter-opener(
  num: 8,
  part: "Part III · Afternoon Introduction: Scaling Up",
  title: "Zero-Color Concurrency and Deterministic Chaos",
  subtitle: "Completing the afternoon tour: 8.6 ns fibers without async/await, stack-borrowing parallel scopes, compile-time deadlock refusal, and deterministic chaos testing.",
)

== 8.1 Concurrency Without Function Coloring or `Arc` Ceremonies

Most languages exact a heavy toll as soon as your program does two things at once: unstructured OS threads demand `'static`
ownership (wrapping stack data in `Arc<T>`), while `async`/`await` splits libraries into incompatible function "colors."

Gödel avoids both. Concurrent tasks run on stack-switching fibers (`~8.6 ns` switch) multiplexed across an OS work-stealing
pool (`std.task`). You write normal, direct-style `! Task` functions—no `async`, no `.await`. When a fiber performs I/O
(`std.net_fiber`), only that fiber parks while the worker thread runs other ready fibers over batched `io_uring` completions.

== 8.2 `Task.scope`, Work-Stealing Loops, and `Send` / `Share`

Inside `Task.scope(s => { ... })`, every fiber spawned on `s` is guaranteed to finish before `Task.scope` returns, and the
compiler prevents `s` from escaping. Paired with two compiler-derived traits—*`Send`* (safe to move `own` across fibers)
and *`Share`* (safe to read concurrently)—parallel code stays remarkably uncluttered (Listing 9):

1. *Zero-copy stack borrows:* Spawned workers read stack values (`cal` and `samples`) directly in place—zero `Arc`
   allocations and zero `<'a>` annotations.
2. *Disjoint variable & slice mutation:* Two fibers can write distinct stack variables (`left_sum` vs. `right_sum`), struct
   fields, or non-overlapping slice halves concurrently; overlapping mutable captures fail to compile.
3. *One-line data parallelism:* `Task.par_for_mut` and `std.par_iter` (`par_map`, `par_reduce`, `par_sort`) split work
   across cores via work-stealing deques, while `std.chan` provides linear `Spsc` rings whose endpoints cannot be leaked.

#code-listing(
  file: "examples/ch08_concurrency_chaos.gl",
  title: "Work-stealing Task.par_for_mut, stack-borrowing Task.scope, and a linear lock-free Spsc ring",
  status: "verified · canonical",
)

== 8.3 Locks That Refuse Deadlocks—and `@[chaos]` Simulation

Holding a mutex across a network call is the concurrent equivalent of parking diagonally across the fire lane because you
are "just running inside for a second." `std.sync` and `std.chaos` eliminate three notorious classes of production outages:

- *Locks that guard invariants and forbid blocking (`InvMutex`):* `InvMutex<{ x: T | Inv(x) }>` verifies that `Inv(x)`
  holds again before unlocking, and carries `lacks Task, Net` on its critical-section callback—so holding a lock across a
  fiber yield or socket read is a *compile-time error*.
- *Compile-time lock-order enforcement (`RankedMutex`):* Each lock carries a static rank; acquiring a lower-ranked lock
  while holding a higher-ranked one fails to compile, ruling out `A -> B` / `B -> A` lock-order deadlocks statically.
- *Deterministic Distributed Chaos (`@[chaos]`):* Real distributed bugs hide in coincidences—a network partition
  mid-election followed by packet reordering and a power cut before `fsync`. Marking a test `@[chaos]` (`std.chaos`) runs
  your multi-node state machine against deterministic virtual clocks, lossy networks, and crash-consistent disks at *over
  `86,000` schedules/sec*, printing the exact 64-bit seed on failure for sub-millisecond replay.

#why-box(title: "End of the Afternoon Core — Ready for Real Systems")[
  In eight short chapters you have covered the entire core language. Next come four deep dives: solving backend problems
  with `std.*` (Chapters 9–10), GPUs from zero to hero (Chapter 11), hardware RTL concepts (Chapter 12), and the
  super-optimizer and `gkernel` proof referee (Chapters 13–15).
]
