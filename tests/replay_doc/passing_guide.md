# Verified Doc-Tests Passing Suite

This document exercises every `godel doc --check` feature.

## 1. Runnable `main` block

```godel
def fib (n : u32) : u32 :=
  var a : u32 := 0
  var b : u32 := 1
  for _ in 0..n do
    let nxt := a + b
    a := b
    b := nxt
  a

def main ! IO :=
  print_u32 (fib 10)
  print_nl ()
```

## 2. Runnable `test` block

```godel
def clamp_u32 (x lo hi : u32) : u32 :=
  if x < lo then lo else if x > hi then hi else x

test "clamp bounds" :=
  assert clamp_u32 5 0 3 = 3
  assert clamp_u32 2 0 3 = 2
  assert clamp_u32 0 1 9 = 1
```

## 3. Prelude reuse via `@def`

<!-- godel-prelude
@def clamp_u32
-->
```godel
test "clamp reused from earlier block" :=
  assert clamp_u32 100 10 20 = 20
```

## 4. `no_run` check-only block

```godel no_run
def pure_double (x : u64) : u64 := x * 2
```

## 5. `compile_fail` blocks (type error + ownership error)

```godel compile_fail
def bad_type (x : u32) : Bool := x + 1
```

```godel,compile_fail
def use_after_move (own xs : Vec u8) : usize :=
  let ys := xs
  xs.len + ys.len
```

## 6. `ignore` block (pseudocode)

```godel ignore
this is not valid godel syntax $$$
```

<!-- godel-check: skip: sketch -->
```godel
def incomplete_sketch (x : ???) := ...
```
