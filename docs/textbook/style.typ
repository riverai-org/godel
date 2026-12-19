// style.typ — Fine-Press Book Design System for "Programming in Gödel"

#let c-indigo = rgb("#162F52")
#let c-indigo-soft = rgb("#F3F6FB")
#let c-indigo-border = rgb("#C8D5E6")

#let c-plum = rgb("#661F4E")
#let c-plum-soft = rgb("#FAF3F8")
#let c-plum-border = rgb("#DFC4D6")

#let c-teal = rgb("#0C585A")
#let c-teal-soft = rgb("#F1F8F8")
#let c-teal-border = rgb("#BCD9DA")

#let c-amber = rgb("#8A3E10")
#let c-amber-soft = rgb("#FCF6F0")
#let c-amber-border = rgb("#E6CDB6")

#let c-ink = rgb("#1B212C")
#let c-muted = rgb("#586374")
#let c-code-bg = rgb("#F8F9FB")
#let c-code-border = rgb("#DDE3ED")
#let c-rule = rgb("#D3DCE8")

#let font-serif = ("Libertinus Serif", "DejaVu Serif")
#let font-sans = ("Liberation Sans", "DejaVu Sans")
#let font-mono = ("DejaVu Sans Mono", "Liberation Mono")

#let listing-counter = counter("godel-listing")
#let figure-counter = counter("godel-figure")

#let badge(label, bg: c-indigo-soft, fg: c-indigo, stroke-col: c-indigo-border) = {
  box(
    fill: bg,
    stroke: 0.45pt + stroke-col,
    radius: 2pt,
    inset: (x: 5pt, y: 1.8pt),
    baseline: 15%,
    text(font: font-sans, size: 6.6pt, weight: "bold", tracking: 0.35pt, fill: fg, label),
  )
}

#let why-box(title: "Design Note", body) = {
  block(
    width: 100%,
    fill: c-indigo-soft,
    stroke: (left: 2.4pt + c-indigo),
    inset: (left: 11pt, right: 10pt, y: 8.5pt),
    above: 1.05em,
    below: 1.05em,
    breakable: false,
    [
      #block(below: 0.38em, sticky: true)[
        #text(font: font-sans, size: 8.0pt, weight: "bold", tracking: 0.45pt, fill: c-indigo)[
          #upper(title)
        ]
      ]
      #set text(size: 9.55pt, fill: c-ink)
      #set par(leading: 0.58em)
      #body
    ],
  )
}

#let proof-box(title: "How It Works", body) = {
  block(
    width: 100%,
    fill: c-plum-soft,
    stroke: (left: 2.4pt + c-plum),
    inset: (left: 11pt, right: 10pt, y: 8.5pt),
    above: 1.05em,
    below: 1.05em,
    breakable: false,
    [
      #block(below: 0.38em, sticky: true)[
        #text(font: font-sans, size: 8.0pt, weight: "bold", tracking: 0.45pt, fill: c-plum)[
          #upper(title)
        ]
      ]
      #set text(size: 9.55pt, fill: c-ink)
      #set par(leading: 0.58em)
      #body
    ],
  )
}

#let pitfall-box(title: "Watch Out", body) = {
  block(
    width: 100%,
    fill: c-amber-soft,
    stroke: (left: 2.4pt + c-amber),
    inset: (left: 11pt, right: 10pt, y: 8.5pt),
    above: 1.05em,
    below: 1.05em,
    breakable: false,
    [
      #block(below: 0.38em, sticky: true)[
        #text(font: font-sans, size: 8.0pt, weight: "bold", tracking: 0.45pt, fill: c-amber)[
          #upper(title)
        ]
      ]
      #set text(size: 9.55pt, fill: c-ink)
      #set par(leading: 0.58em)
      #body
    ],
  )
}

#let snippet(code) = {
  block(
    width: 100%,
    fill: c-code-bg,
    stroke: (left: 1.8pt + c-indigo-border, top: 0.45pt + c-code-border, right: 0.45pt + c-code-border, bottom: 0.45pt + c-code-border),
    radius: 2pt,
    inset: (x: 9pt, y: 6.5pt),
    above: 0.75em,
    below: 0.75em,
    breakable: false,
    [
      #set text(font: font-mono, size: 7.75pt)
      #set par(leading: 0.49em, justify: false)
      #code
    ],
  )
}

#let strip-module-line(s) = {
  let lines = s.trim().split("\n")
  let filtered = if lines.len() > 0 and lines.first().starts-with("module ") {
    lines.slice(1)
  } else {
    lines
  }
  filtered.join("\n").trim()
}

#let code-listing(
  file: none,
  title: "",
  status: "verified",
  proved: false,
  code-text: none,
) = {
  listing-counter.step()
  let accent = if proved { c-plum } else { c-indigo }
  let hdr-bg = if proved { rgb("#F6EEF4") } else { rgb("#EFF3F9") }
  let b-border = if proved { c-plum-border } else { c-indigo-border }
  let raw-src = if code-text != none { code-text } else { read(file) }
  let src = strip-module-line(raw-src)
  let line-count = src.split("\n").len()
  block(
    width: 100%,
    stroke: (left: 2.2pt + accent, top: 0.55pt + c-code-border, right: 0.55pt + c-code-border, bottom: 0.55pt + c-code-border),
    radius: (right: 2.5pt),
    clip: true,
    above: 1.05em,
    below: 1.05em,
    breakable: line-count > 34,
    [
      #block(
        width: 100%,
        fill: hdr-bg,
        inset: (x: 9pt, y: 5pt),
        below: 0pt,
        sticky: true,
        stroke: (bottom: 0.5pt + c-code-border),
      )[
        #grid(
          columns: (1fr, auto),
          column-gutter: 8pt,
          align: (left + horizon, right + horizon),
          [
            #text(font: font-sans, size: 7.5pt, weight: "bold", tracking: 0.3pt, fill: accent)[
              LISTING #context listing-counter.display()
            ]
            #h(5pt)
            #text(font: font-serif, size: 8.8pt, weight: "bold", fill: c-ink)[#title]
          ],
          badge(status, bg: white, fg: accent, stroke-col: b-border),
        )
      ]
      #block(
        width: 100%,
        fill: c-code-bg,
        inset: (x: 9.5pt, y: 7.5pt),
        above: 0pt,
      )[
        #set text(font: font-mono, size: 7.7pt)
        #set par(leading: 0.50em, justify: false)
        #raw(src, lang: "godel", block: true)
      ]
    ],
  )
}

#let compare-code(
  left-title: "First Attempt",
  right-title: "In Gödel",
  left-code,
  right-code,
) = {
  block(
    width: 100%,
    above: 0.95em,
    below: 0.95em,
    breakable: false,
    grid(
      columns: (1fr, 1fr),
      column-gutter: 8pt,
      block(
        width: 100%,
        fill: c-code-bg,
        stroke: (top: 1.8pt + c-amber, left: 0.5pt + c-code-border, right: 0.5pt + c-code-border, bottom: 0.5pt + c-code-border),
        radius: 2pt,
        inset: 0pt,
        [
          #block(width: 100%, fill: c-amber-soft, inset: (x: 7.5pt, y: 4.5pt), below: 0pt, stroke: (bottom: 0.45pt + c-code-border))[
            #text(font: font-sans, size: 7.3pt, weight: "bold", fill: c-amber)[#left-title]
          ]
          #block(width: 100%, inset: (x: 7.5pt, y: 6.5pt), above: 0pt)[
            #set text(font: font-mono, size: 7.25pt)
            #set par(leading: 0.48em, justify: false)
            #left-code
          ]
        ],
      ),
      block(
        width: 100%,
        fill: c-code-bg,
        stroke: (top: 1.8pt + c-teal, left: 0.5pt + c-code-border, right: 0.5pt + c-code-border, bottom: 0.5pt + c-code-border),
        radius: 2pt,
        inset: 0pt,
        [
          #block(width: 100%, fill: c-teal-soft, inset: (x: 7.5pt, y: 4.5pt), below: 0pt, stroke: (bottom: 0.45pt + c-code-border))[
            #text(font: font-sans, size: 7.3pt, weight: "bold", fill: c-teal)[#right-title]
          ]
          #block(width: 100%, inset: (x: 7.5pt, y: 6.5pt), above: 0pt)[
            #set text(font: font-mono, size: 7.25pt)
            #set par(leading: 0.48em, justify: false)
            #right-code
          ]
        ],
      ),
    ),
  )
}

#let book-table(columns: (), headers: (), ..rows) = {
  block(
    width: 100%,
    above: 0.85em,
    below: 0.85em,
    breakable: false,
  )[
    #set text(size: 8.85pt)
    #set par(justify: false, leading: 0.48em)
    #table(
      columns: columns,
      stroke: (_, y) => (
        top: if y == 0 { 1.1pt + c-indigo } else if y == 1 { 0.6pt + c-indigo } else { none },
        bottom: 0.35pt + rgb("#E3E8F0"),
      ),
      inset: (x: 6pt, y: 5pt),
      fill: (_, y) => if y == 0 { rgb("#F2F5FA") } else if calc.even(y) { rgb("#FAFBFD") } else { white },
      table.header(
        ..headers.map(h => text(font: font-sans, size: 7.6pt, weight: "bold", tracking: 0.2pt, fill: c-indigo, h)),
      ),
      ..rows,
    )
    #v(-0.85em)
    #line(length: 100%, stroke: 1.0pt + c-indigo)
  ]
}

#let arch-figure(caption: "", body) = {
  figure-counter.step()
  block(
    width: 100%,
    above: 1.05em,
    below: 1.05em,
    breakable: false,
    [
      #block(
        width: 100%,
        fill: rgb("#FAFBFD"),
        stroke: 0.55pt + c-code-border,
        radius: 3pt,
        inset: (x: 11pt, y: 9.5pt),
        body,
      )
      #if caption != "" [
        #v(4pt)
        #align(center)[
          #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-indigo)[
            Figure #context figure-counter.display().
          ]
          #h(3pt)
          #text(font: font-serif, style: "italic", size: 8.8pt, fill: c-muted)[#caption]
        ]
      ]
    ],
  )
}

#let chapter-opener(num: 1, part: "", title: "", subtitle: "", time-est: "15 min") = {
  pagebreak(weak: true)
  v(0.08in)
  block(width: 100%, below: 1.25em)[
    #grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      text(font: font-sans, size: 7.8pt, weight: "bold", tracking: 1.5pt, fill: c-plum)[
        #if num == 0 [APPENDIX] else [#upper(part)]
      ],
      if num > 0 {
        let num-str = if num < 10 { "0" + str(num) } else { str(num) }
        text(font: font-serif, size: 28pt, weight: "bold", fill: rgb("#D0DAE8"))[#num-str]
      } else {
        badge(time-est, bg: c-teal-soft, fg: c-teal, stroke-col: c-teal-border)
      },
    )
    #v(2pt)
    #line(length: 100%, stroke: 1.4pt + c-indigo)
    #v(8pt)
    #heading(level: 1, outlined: true)[#title]
    #if subtitle != "" [
      #v(5pt)
      #text(font: font-serif, style: "italic", size: 10.8pt, fill: c-muted)[#subtitle]
    ]
    #v(8pt)
    #line(length: 100%, stroke: 0.45pt + c-rule)
  ]
}

#let diag-node(title, detail, fill-col: c-indigo-soft, border-col: c-indigo, title-col: c-indigo) = {
  block(
    width: 100%,
    fill: fill-col,
    stroke: (left: 2.2pt + border-col, top: 0.5pt + border-col.lighten(55%), right: 0.5pt + border-col.lighten(55%), bottom: 0.5pt + border-col.lighten(55%)),
    radius: 2.5pt,
    inset: (x: 9pt, y: 5.5pt),
    [
      #text(font: font-sans, size: 8.0pt, weight: "bold", fill: title-col)[#title]
      #h(6pt)
      #text(font: font-serif, size: 8.5pt, fill: c-ink)[#detail]
    ],
  )
}

#let diag-arrow(label) = {
  align(center)[
    #v(-2.5pt)
    #text(font: font-serif, style: "italic", size: 8.0pt, fill: c-muted)[↓ #label]
    #v(-2.5pt)
  ]
}
