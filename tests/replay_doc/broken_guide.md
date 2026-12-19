# Intentionally Broken Doc-Tests Suite

## 1. Type error on line 7

```godel
def broken_add (x : u32) : u32 :=
  x + true
```

## 2. `compile_fail` block that unexpectedly compiles (line 13)

```godel compile_fail
def actually_valid (x : u32) : u32 := x + 1
```

## 3. Runnable `main` that traps at runtime (line 20)

```godel
def main ! IO :=
  let arr : [u32; 2] := [10, 20]
  let idx : usize := 5
  print_u32 arr[idx]
```
