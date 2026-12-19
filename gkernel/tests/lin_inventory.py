#!/usr/bin/env python3
"""lin_inventory.py FILE.lin [--files PREFIX]: what Lin constructs a program uses, with counts.

The input is `godel emit-lin PROGRAM` (for the kernel: gkernel/kernel/k1jobs.gdl or k1check.gdl).
Only the functions whose first source position is in a file under PREFIX (default `gkernel/`) are
counted; the library's functions they call are listed apart by name. For each construct: how many
functions use it and how many statements. Also the call graph's strongly connected components
(mutual recursion) and the self-recursive functions. Written for worker `leangen` (R1): the emitter
of the shallow model must cover every row. Plain text on standard output."""
import re, sys, collections

path = sys.argv[1]
prefix = 'gkernel/'
if '--files' in sys.argv: prefix = sys.argv[sys.argv.index('--files') + 1]
text = open(path).read()
files = {int(m.group(1)): m.group(2) for m in re.finditer(r'^file (\d+) "([^"]*)"', text, re.M)}
structs = {m.group(1): m.group(2) for m in re.finditer(r'^struct (\S+) \{(.*)\}$', text, re.M)}
datas = re.findall(r'^(?:data|enum|type) (\S+)', text, re.M)
fns = {}
for m in re.finditer(r'^fn (\S+?)\((.*?)\) -> (.*?) \{\n(.*?)^\}', text, re.M | re.S):
    fns[m.group(1)] = (m.group(2), m.group(3), m.group(4))

def file_of(body):
    m = re.search(r'@(\d+):\d+:\d+', body)
    return files.get(int(m.group(1)), '?') if m else '?'

mine = {f for f, (_, _, b) in fns.items() if file_of(b).startswith(prefix)}
F = collections.Counter(); S = collections.Counter()   # functions using, statements
def hit(key, fn, n=1):
    if n: F[key] += 1; S[key] += n
calls = {}
ALLOC = ['vec_new', 'vec_with_capacity', 'vec_push', 'vec_pop', 'vec_extend', 'vec_truncate', 'box_new', 'unbox']
for f in mine:
    params, ret, body = fns[f]
    lines = body.split('\n')
    cs = re.findall(r'\bcall (\S+?)\(', body)
    calls[f] = set(cs)
    hit('call (any)', f, len(cs))
    for p in ALLOC:
        hit('prim ' + p, f, len(re.findall(r'= %s\(' % p, body)))
    hit('alloc: any of ' + ', '.join(ALLOC), f, sum(len(re.findall(r'= %s\(' % p, body)) for p in ALLOC))
    hit('rhs rep (array/vec filled by repetition)', f, len(re.findall(r'= rep\(', body)))
    stores = [l for l in lines if re.match(r'\s*\S+ := ', l)]
    hit('store (p := a), any', f, len(stores))
    hit('store into an element (p[i] := a)', f, sum(1 for l in stores if '[' in l.split(':=')[0]))
    hit('store into a field two or more deep (a.b.c := v)', f, sum(1 for l in stores if l.split(':=')[0].count('.') >= 2))
    mutargs = re.findall(r'\bmut ([A-Za-z_0-9.\[\]]+)', body)
    hit('mut argument (to a call or prim)', f, len(mutargs))
    hit('mut argument that is a part of a variable (mut a.b)', f, sum(1 for a in mutargs if '.' in a or '[' in a))
    hit('mut argument two or more deep (mut a.b.c)', f, sum(1 for a in mutargs if a.count('.') >= 2))
    hit('own argument', f, len(re.findall(r'\bown [A-Za-z_]', body)))
    hit('mut parameter', f, len(re.findall(r'(?:^|, )mut ', params)))
    hit('loop', f, len(re.findall(r'\bloop \S+\(', body)))
    hit('continue', f, len(re.findall(r'\bcontinue \S+\(', body)))
    hit('join', f, len(re.findall(r'\bjoin \S+\(', body)))
    hit('case on a bool', f, len(re.findall(r'^\s*true => \{', body, re.M)))
    hit('case on a constructor', f, len(re.findall(r'^\s*[A-Za-z_]\w*\(.*\) => \{|^\s*[A-Z]\w* => \{', body, re.M)))
    hit('case on an integer', f, len(re.findall(r'^\s*-?\d+\w* => \{', body, re.M)))
    hit('trap', f, len(re.findall(r'\btrap "', body)))
    hit('ext (I/O operation)', f, len(re.findall(r'= ext\b|\bext \w+\(|= (?:print_\w+|read_file|file_size|arg_count|arg|exit|eprint_\w+)\(', body)))
    hit('string literal / lit_bytes', f, len(re.findall(r'"[^"]*"str|= lit_bytes\(|: str = "', body)))
    hit('static (a global)', f, len(re.findall(r'= static ', body)))
    hit('drop', f, len(re.findall(r'^\s*drop ', body, re.M)))
    hit('slice range (a[i..j])', f, len(re.findall(r'\[[^\]]*\.\.[^\]]*\]', body)))
    hit('box/deref projection (*)', f, len(re.findall(r'\.\*|\*[a-z_]', body)))
    hit('tuple value', f, len(re.findall(r'= \(', body)))
    hit('struct value', f, len(re.findall(r'= [A-Z]\w* \{', body)))
    hit('parameter or result of type vec', f, len(re.findall(r'\bvec ', params + ' ' + ret)))
    for p in ['add_wrap', 'sub_wrap', 'mul_wrap', 'shl', 'shr', 'xor', 'and', 'or', 'conv', 'trunc', 'bitcast', 'add_ov', 'mul_ov']:
        hit('prim ' + p, f, len(re.findall(r'= %s\(' % p, body)))

# the call graph inside the program's own functions, and its strongly connected components
idx = {}; low = {}; on = set(); st = []; comps = []; c = [0]
sys.setrecursionlimit(100000)
def visit(v):
    idx[v] = low[v] = c[0]; c[0] += 1; st.append(v); on.add(v)
    for w in calls.get(v, ()):
        if w not in mine: continue
        if w not in idx: visit(w); low[v] = min(low[v], low[w])
        elif w in on: low[v] = min(low[v], idx[w])
    if low[v] == idx[v]:
        comp = []
        while True:
            w = st.pop(); on.discard(w); comp.append(w)
            if w == v: break
        comps.append(comp)
for v in sorted(mine):
    if v not in idx: visit(v)
mutual = sorted((c for c in comps if len(c) > 1), key=len, reverse=True)
selfrec = sorted(f for f in mine if f in calls[f] and not any(f in c for c in mutual))
lib = collections.Counter(g for f in mine for g in calls[f] if g not in mine)

print('Lin inventory of %s: %d functions of the program under %s (of %d in the file), %d lines of Lin'
      % (path, len(mine), prefix, len(fns), sum(fns[f][2].count('\n') for f in mine)))
print('structs: %d (nested: %d hold another struct or a vec)' % (len(structs), sum(1 for s in structs.values() if re.search(r':\s*(vec|[A-Z])', s))))
print()
print('%-62s %10s %11s' % ('construct', 'functions', 'statements'))
for k in sorted(F, key=lambda k: -F[k]):
    print('%-62s %10d %11d' % (k, F[k], S[k]))
print()
print('mutual recursion: %d groups, %d functions; sizes %s' % (len(mutual), sum(len(c) for c in mutual), [len(c) for c in mutual]))
for c in mutual[:3]:
    print('  group of %d, e.g. %s' % (len(c), ', '.join(sorted(c)[:6])))
print('self-recursive (outside those groups): %d, e.g. %s' % (len(selfrec), ', '.join(selfrec[:6])))
print('library functions called: %d, most called: %s' % (len(lib), ', '.join('%s %d' % kv for kv in lib.most_common(12))))
