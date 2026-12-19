# Conventions of the translation (gkernel/kernel)

How a definition of the Lean source is written in Godel. Agreed by the three threads that wrote
the port on 22 November 2026 (it was the section "Conventions" of their plan); "the twin" is
con-ron's Lean program (THIRD_PARTY.md). A place that does not follow a rule says so under a
departure tag (DEPARTURES.md).


**Names.** A twin function `fooBar` becomes `foo_bar`; a `?` suffix is
dropped (`find?` is `find`, `lvlEq?` is `lvl_eq`). A function in the monad
`AM` is a method of the state: `def AState.foo_bar (mut s : AState) ..`. A
pure function on a record keeps its receiver (`IFEnv.find`). One Godel
function per twin function, in the twin's order, with the twin's name in a
doc comment where the name alone is not enough. Constructors of your own
`data` types are CamelCase (`ELam`, `DefnInfo`): surface revision 3 makes a
lower-case name in a pattern a binder. Otherwise write what the installed
driver compiles today (`some`/`none`, `Bool`, no `def f ()`); a script
migrates the rest later.

**Types.**

| Twin | Godel |
|---|---|
| `EIdx`, `NIdx`, `LIdx`, `LsIdx` | `u32` (a handle; no typed wrapper exists) |
| `Nat` that is a de Bruijn index, a count of fields or parameters, a depth, the fuel of an expression walk (`coreWalkFuel` = 4000000000) | `u32` |
| `Nat` that is the fuel of the knot (`checkFuel` = 2^62) | `u64` |
| `Nat` that is the value of a literal | `BigNat` of `gkernel/nat.gdl` (import `gkernel.nat`), or the literal's node (`ELit k x y`, store.gdl) where the twin only passes it on |
| `List`/`Array` of handles, built and consumed in a function | `Vec u32`; as a parameter `Slice u32` |
| a list kept in a record (`levelParams`, `all`, `ctors`, rules, bodies) | the number of a list in `s.lists` (monad.gdl, D7): `s.lists.add v`, `s.lists.len k`, `s.lists.at k i`, `s.lists.push_to k &out` |
| `Option α`, `Bool`, pairs | the same |
| `IFEnv`, `IConstantInfo`, `IConstantVal`, `IIndCaps`, `IRecRule`, `IProjTable`, `IProjEntry`, `IDeclaration` | env.gdl, same names; the environment grows in place (D8) |
| `Std.HashMap (a × b) c` | `Memo` (two `u32` keys, a `u32` value; a single key takes 0 as the second; a `Bool` value is 0 or 1), `Memo3` (three keys): monad.gdl |
| `String` in an error | a literal, passed to `s.fail` |
| `CheckMode` | `u8`: 0 verified, 1 trusted |
| `CoreFnsA` (the record of the knot's six functions) | `Knot` (below) |

**Failure.** The monad's `Except` is the state's `err` (0 none, 1
`notImplemented`, 2 `invalid`, 3 `internal`, 4 `native`) and a text in
five parts, printed in this order: `err_pre`, `err_msg`, the name
`err_name` (rendered by con-leche's `Display`, gkernel/kernel/display.gdl),
`err_post`, the bytes `err_tail`. `fail (.invalid "x")` is `s.fail 2 "x"`,
which returns 0; `s.fail_name 2 "text: " n` where the twin's text ends in
a name; `s.fail_pre cls pre msg n`; `s.fail_post cls pre n post` for a name
in the middle; `s.fail_tail cls pre bytes` for a text composed with
numbers or several names (`push_dec`, `push_str`, `s.display_name &t h`,
`display.render_str &t bytes`); the first failure is kept. THE TEXT IS THE TWIN'S,
character for character: the comparison includes the messages.
`failDanglingE` is `s.fail_dangling_e`. AFTER EVERY CALL THAT CAN FAIL:
`if s.err != 0 then return <any value>`, so that nothing more is interned
or stored after a failure (the twin's state after a failure does not
exist; ours must not go on). A function that cannot fail needs none of
this (it still takes `mut s`: see below).

**Fuel.** The twin's `match fuel with | 0 => fail .. | fuel + 1 => ..` is
`if fuel = 0 then return s.fail 3 "fuel exhausted: name"` and `fuel - 1`
below, with `decreases fuel`. A mutual group of a `Go` and its arms
(measure `(fuel, 0)` and `(fuel, 1)` in the twin) is `decreases 2 * fuel`
and `decreases 2 * fuel + 1` (exprops.gdl shows it).

**The knot.** The twin ties `whnfCore`, `whnf`, `infer`, `defeq`, `defeqE`,
`inferIO` through a record `r : CoreFnsA` built by `coreKnot mode eager fe
wrap fuel` (Core.lean, its last hundred lines; `wrap` is always `id` in the
pure fold). In Godel the record is a small plain structure, and the six
fields are six functions of family A that do what `coreKnot` does at
`fuel + 1` (fail at 0; look the memo up; call the body with the knot one
lower; store):

    struct Knot where          -- in core.gdl (family A)
      mode : u8                -- CheckMode
      eager : Bool
      io : Bool                -- the twin's `CoreFnsA.ioView`: `infer` is `inferIO`
      fuel : u64

    def AState.r_whnf_core (mut s : AState) (fe : IFEnv) (r : Knot) (cheap : Bool) (d : u32) (e : u32) : u32 ! Alloc
    def AState.r_whnf      (mut s : AState) (fe : IFEnv) (r : Knot) (d : u32) (e : u32) : u32 ! Alloc
    def AState.r_infer     (mut s : AState) (fe : IFEnv) (r : Knot) (d : u32) (e : u32) : u32 ! Alloc
    def AState.r_defeq     (mut s : AState) (fe : IFEnv) (r : Knot) (d : u32) (a b : u32) : Bool ! Alloc
    def AState.r_defeq_e   (mut s : AState) (fe : IFEnv) (r : Knot) (d : u32) (a b : u32) : Bool ! Alloc
    def AState.r_infer_io  (mut s : AState) (fe : IFEnv) (r : Knot) (d : u32) (e : u32) : u32 ! Alloc

    -- what the other families call (the twin's `whnf`, `inferTypeCore`, `isDefEqCore`, `ensureSortCore`):
    def AState.whnf             (mut s : AState) (fe : IFEnv) (mode : u8) (fuel : u64) (depth : u32) (e : u32) : u32 ! Alloc
    def AState.infer_type_core  (mut s : AState) (fe : IFEnv) (mode : u8) (fuel : u64) (depth : u32) (e : u32) : u32 ! Alloc
    def AState.is_def_eq_core   (mut s : AState) (fe : IFEnv) (mode : u8) (fuel : u64) (depth : u32) (a b : u32) : Bool ! Alloc
    def AState.ensure_sort_core (mut s : AState) (fe : IFEnv) (mode : u8) (fuel : u64) (depth : u32) (e : u32) : u32 ! Alloc

A twin function with a parameter `r : CoreFnsA` takes `r : Knot` in the
same place, and `r.whnf d e` becomes `s.r_whnf fe r d e`. The environment
`fe` is a separate parameter in the twin's bodies and stays one. All of
this is one mutual recursion, so all of it is in ONE Godel module.

**SUPERSEDED 15:52 UTC: READERS ARE PLAIN.** The back end's rule (a plain
structure parameter is borrowed, installed 15:04:03) removed the copy, and
the text was rewritten by `k1/plain/mkplain.py` (every `mut` parameter its
function only reads is plain: 184 of 1,354; fixpoint over the text, the
compiler confirms), verified identical on fill, the server, `Init`, the
corpus and the built inputs, and adopted into base/, a/, b/ (`k1/mine/adopt.sh`;
the text of before: `k1/old/pre-adopt-1552/`). New text: write a reader plain;
run `mkplain.py --src k1/mine/twin --dst DIR` to see what else can be. A
function with a `mut` parameter called in a `spec` denotes the pair (result,
state): specifications call plain readers. What follows is the rule of
before, kept for the record.

**THE STATE IS ALWAYS `mut`** (rule of 12:57 UTC, measured). On the native
back end a function that holds the state as `mut s` and passes `s`, or a
part of it such as `s.store`, to a function that takes it PLAIN copies the
whole structure first (7,696 bytes per call; found by
sampling: 51% of the run). So: every function that takes the state, a
store, a table or a memo of the state takes it as `mut`, ALSO WHEN IT ONLY
READS: `def AState.view_app (mut s : AState) (h : u32)`, `def Memo.get (mut
m : Memo) ..`, `def EStore.derived (mut st : EStore) ..`. Measured on the
trial's operations: 1.3 s of CPU before, 0.46 s after, the twin compiled by
Lean 1.0 s, same output. The base is written that way since 12:57. The
environment `fe : IFEnv` stays plain where it is only read (a plain
parameter passed on as a plain argument is not copied); a function that
needs `fe` and the state takes `(fe : IFEnv) (mut s : AState)` or the other
order as the twin's parameters suggest. Do not call a function with a plain
state parameter from one that has it `mut`: there must be none.

**Order of parameters.** `mut s : AState` first, then the twin's
parameters in the twin's order.

**Back end.** Build and run on the native back end only: `godel build X.gdl
-o BIN --backend a64` (the C back end is 33 times slower on a structure
parameter). `GODEL_PATH=.` so that `gkernel.*` modules
are found. `godel check FILE` (types, effects, termination, ownership) is
the fast loop: seconds.

**Known traps of the language** (each cost me time):
- a call with `&` (a `mut` argument) may not stand inside a condition:
  bind its result with `let` first;
- binding a field that is not plain data with `let` MOVES it out of the
  structure; read through the path instead (`s.store.pers.apps.size`);
- a constructor shares the name space of functions (`max` is the built-in);
  `handle`, `xor`, `band`, `bor`, `at`? are reserved (if a name is refused, rename);
- never name a function `T.rec` for a `data` type `T`;
- Lean's `UInt32`/`UInt64` arithmetic wraps: `*%`, `+%`; plain `+` traps;
- `Str.byte` needs `import std.text`; there is no `print_i8` (use `print_i64 (x as i64)`);
- a `match` is a statement and an expression; an arm that only fails can be
  `let _e := s.fail ..` followed by the value;
- recursive `data` types work (a tree of levels is fine);
- no closures in records: the knot is the structure above.
- `proof`, `ok`, `err` cannot be binder names in a pattern (`| some ok =>` is
  "constructor 'ok' used with 0 arguments"); inside `def T.none` the word
  `none` is the method itself (found by gk-ind);
- a `struct` parameter that is stored or returned must be `own`;
- two modules imported together may not define the same top-level name.
- A LOOP OF THE TWIN IS A `while` (rule of 14:06 UTC). The native back end
  does not turn a self call in tail position into a jump when the function
  has a plain structure parameter (`r : Knot`) or a `mut` vector parameter:
  `whnf_core_loop` had a 448-byte frame and overflowed 8 MB after about
  18,000 steps where the twin runs in constant stack (fixture
  `whnf_core_loop` of con-leche's corpus). Same statements, same order,
  in a `while`.
- A multi-line condition cannot end a line with `or`/`and`: write several
  `if .. then return true`.

