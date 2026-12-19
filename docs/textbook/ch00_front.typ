// ch00_front.typ — Cover Page, Preface, Two-Stage Reading Plan, and Table of Contents
#import "style.typ": *

// ---------------------------------------------------------------------------
// Cover Page
// ---------------------------------------------------------------------------
#page(
  margin: 0in,
  header: none,
  footer: none,
  fill: rgb("#11233D"),
)[
  #set par(justify: false)
  #place(
    top + right,
    dx: 0in,
    dy: 0in,
    rect(width: 2.05in, height: 9.75in, fill: rgb("#172E4E")),
  )
  #place(
    top + left,
    dx: 0.72in,
    dy: 0in,
    rect(width: 3pt, height: 9.75in, fill: rgb("#C88B4E")),
  )

  #pad(left: 1.08in, right: 0.85in, top: 1.15in, bottom: 0.85in)[
    #text(
      font: font-sans,
      size: 8.2pt,
      weight: "bold",
      tracking: 2.2pt,
      fill: rgb("#DFAA73"),
    )[SYSTEMS, GPUS, HARDWARE & PROOF IN ONE LANGUAGE]

    #v(0.28in)

    #text(
      font: font-serif,
      size: 36pt,
      weight: "bold",
      fill: white,
    )[Programming in Gödel]

    #v(0.16in)

    #text(
      font: font-serif,
      style: "italic",
      size: 14.2pt,
      fill: rgb("#D7E2F1"),
    )[“Beware of bugs in the above code; I have only proved it correct, not tried it.”]
    #linebreak()
    #v(2pt)
    #text(
      font: font-sans,
      size: 8.8pt,
      tracking: 0.4pt,
      fill: rgb("#9EB4D1"),
    )[— Donald E. Knuth (1977)]

    #v(0.35in)
    #line(length: 100%, stroke: 0.7pt + rgb("#34517A"))
    #v(0.30in)

    #block(
      width: 100%,
      fill: rgb("#0C1A2E"),
      stroke: 0.7pt + rgb("#314D73"),
      radius: 4pt,
      inset: (x: 16pt, y: 15pt),
    )[
      #text(font: font-sans, size: 7.5pt, weight: "bold", tracking: 1.3pt, fill: rgb("#DFAA73"))[
        TRIED ON REAL SILICON · PROVED DOWN TO MACHINE SEMANTICS
      ]
      #v(9pt)
      #text(font: font-serif, size: 10.0pt, fill: rgb("#DCE6F5"))[
        Gödel is a self-hosted systems, GPU, and hardware design language where readable everyday code,
        millisecond mathematical proofs, and bare-metal speed live together—with no garbage collector,
        no lifetime annotations, and no #text(font: font-mono, size: 8.5pt, fill: rgb("#8FD3F4"))[async]/#text(font: font-mono, size: 8.5pt, fill: rgb("#8FD3F4"))[await] split.
      ]
      #v(11pt)
      #grid(
        columns: (1fr, 1fr, 1fr),
        column-gutter: 8pt,
        rect(width: 100%, fill: rgb("#152B4B"), stroke: 0.6pt + rgb("#4D78AD"), radius: 3pt, inset: 8pt)[
          #text(font: font-sans, size: 7.8pt, weight: "bold", fill: rgb("#B8D4F6"))[Systems & std.\*]
          #linebreak()
          #text(font: font-serif, size: 7.9pt, fill: rgb("#B8C8DF"))[Zero-copy parsers, SIMD search, storage, & crypto]
        ],
        rect(width: 100%, fill: rgb("#103237"), stroke: 0.6pt + rgb("#409496"), radius: 3pt, inset: 8pt)[
          #text(font: font-sans, size: 7.8pt, weight: "bold", fill: rgb("#A6EAEB"))[GPUs Zero to Hero]
          #linebreak()
          #text(font: font-serif, size: 7.9pt, fill: rgb("#B8C8DF"))[SIMT warps, bank-free SRAM, & Tensor Cores]
        ],
        rect(width: 100%, fill: rgb("#281730"), stroke: 0.6pt + rgb("#934C7E"), radius: 3pt, inset: 8pt)[
          #text(font: font-sans, size: 7.8pt, weight: "bold", fill: rgb("#F0B8DD"))[Hardware RTL]
          #linebreak()
          #text(font: font-serif, size: 7.9pt, fill: rgb("#B8C8DF"))[Pure circuits, `Sync2FF` CDC, & proved FIFOs]
        ],
      )
    ]

    #v(1fr)

    #grid(
      columns: (1fr, auto),
      column-gutter: 20pt,
      align: (left + bottom, right + bottom),
      [
        #text(font: font-sans, size: 8.5pt, weight: "bold", fill: rgb("#E2EAF5"))[
          An Afternoon Introduction — Plus Full Deep Dives Into std.\*, GPUs, Hardware RTL, and Kernel Internals
        ]
        #linebreak()
        #v(2pt)
        #text(font: font-sans, size: 7.7pt, fill: rgb("#92A7C4"))[
          Every program in this book is formatted, checked, executed, and verified by the self-hosted godel toolchain.
        ]
      ],
      rect(
        fill: rgb("#C88B4E"),
        radius: 2.5pt,
        inset: (x: 9pt, y: 5pt),
        text(font: font-sans, size: 7.8pt, weight: "bold", tracking: 0.4pt, fill: rgb("#11233D"))[GÖDEL EDITION],
      ),
    )
  ]
]

// ---------------------------------------------------------------------------
// Preface
// ---------------------------------------------------------------------------
#page(header: none)[
  #text(font: font-sans, size: 7.8pt, weight: "bold", tracking: 1.5pt, fill: c-plum)[PREFACE]
  #v(3pt)
  #text(font: font-serif, size: 19pt, weight: "bold", fill: c-indigo)[Welcome to Gödel]
  #v(5pt)
  #line(length: 100%, stroke: 1.2pt + c-indigo)
  #v(7pt)

  #set text(size: 9.65pt)
  #set par(leading: 0.57em, spacing: 0.74em)

  When Donald Knuth joked that he had *only proved his code correct, not tried it*, he captured a fault line that ran
  through software engineering for half a century. Low-level languages gave you direct command over cache lines, SIMD
  lanes, GPU warps, and hardware registers—while leaving correctness to code review, fuzzers, and the pager on your
  nightstand. Proof assistants offered genuine mathematical certainty, provided you were willing to leave sockets,
  accelerators, and bare-metal latency behind.

  Gödel brings both halves together in one language designed for working engineers. If you have written Rust, #box[C++],
  Go, Swift, or Python, the surface syntax will feel familiar within five minutes, and you need zero background in formal
  logic to read this book. You write ordinary functions, structs, enums, and loops. When an assumption matters—that a
  slice is non-empty, a packet offset stays in bounds, or a shared-memory access avoids bank conflicts—you state it right
  on the function signature. The compiler verifies that promise in milliseconds and then *uses* it inside the optimizer
  to emit machine code an unverified compiler is not legally allowed to generate.

  === How This Book Is Organized

  Most readers want a smooth, practical path to writing idiomatic Gödel in a single afternoon, followed by deeper chapters
  they can savor by topic. The book is divided accordingly:

  #book-table(
    columns: (auto, 1fr, auto),
    headers: ("Stage", "What You Will Learn", "Pace"),
    [*The Afternoon Intro* #linebreak() *(Chapters 1–8)*], [From your first four-line `.gl` file to idiomatic Gödel 2.0 mastery: explicit overflow modes, `..=` ranges, `@[loop]` & `become` tail calls, `comptime`, zero-allocation `f"..."` strings, structs, enums, `impl`/`trait`, `?.`/`?:`/`if let`/`let..else`/`while let`/`is`/`defer`, `?` errors, lifetime-free memory, `linear` resources, `!` effects, `proof { ... }` blocks, lawful generics, safe floats, SIMD, and zero-color fibers.], [\~2.5 hrs],
    [*Deep Dive: `std.*`* #linebreak() *(Chapters 9–10)*], [Solving four tough systems problems with `std.*`: declarative `graph Name { ... }` columnar arenas, `std.seq` fusion, non-hanging zero-copy parsers, `10 GB/s` SIMD search + Roaring Bitmaps + rate limiters, crash-safe `@[repr(C)]` storage frames + `deriving(WireCodec)`, and constant-time crypto.], [Deep Dive],
    [*GPU Zero to Hero* #linebreak() *(Chapter 11)*], [A self-contained guide from your first GPU vector kernel to warp butterfly reductions, barrier safety, 32-bank XOR shared-memory swizzling, block-scaled Tensor Cores, linear stream tickets, and bare-metal PTX & AMD MI300X compilation.], [Deep Dive],
    [*Hardware RTL* #linebreak() *(Chapter 12)*], [Digital hardware from first principles using the in-tree `std.{rtl,hw,dv,vcd}` core DSL modules: wires vs. flip-flops, eliminating five classic hardware bugs, `Sync2FF` clock crossings, proved `SkidFifo` buffers, and native DV/VCD simulation.], [Deep Dive],
    [*Under the Hood* #linebreak() *(Chapters 13–15)*], [How proofs unlock super-optimizations (`Suite500` beating Peak-LTO Clang on both ARM64 & `x86_64`); inside the `gkernel` proof referee, `gkvm` closures, and zero-axiom native reflection; and where verified software and silicon are headed next.], [Deep Dive],
  )

  Every numbered listing in these pages is a complete, real Gödel file—formatted, typechecked, proved, compiled, and
  executed automatically whenever this book is typeset.
]

// ---------------------------------------------------------------------------
// Table of Contents
// ---------------------------------------------------------------------------
#page(header: none)[
  #text(font: font-sans, size: 7.8pt, weight: "bold", tracking: 1.5pt, fill: c-plum)[CONTENTS]
  #v(3pt)
  #text(font: font-serif, size: 19pt, weight: "bold", fill: c-indigo)[Table of Contents]
  #v(5pt)
  #line(length: 100%, stroke: 1.2pt + c-indigo)
  #v(3pt)

  #set par(leading: 0.27em, spacing: 0.27em)
  #show outline.entry.where(level: 1): it => {
    v(1.2pt, weak: true)
    strong(text(font: font-sans, size: 7.5pt, fill: c-indigo, it))
  }
  #show outline.entry.where(level: 2): it => {
    text(font: font-serif, size: 7.2pt, fill: c-ink, it)
  }
  #outline(title: none, depth: 2, indent: 1.0em)
]
