// book.typ — Master Typst Entrypoint for "Programming in Gödel"
#import "style.typ": *

#set document(
  title: "Programming in Gödel",
  author: "The Gödel Language Project",
)

#set page(
  width: 7.5in,
  height: 9.75in,
  margin: (inside: 0.80in, outside: 0.72in, top: 0.80in, bottom: 0.76in),
  header: context {
    let pg = counter(page).get().first()
    let on-opener = query(heading.where(level: 1)).any(h => h.location().page() == here().page())
    if pg > 3 and not on-opener {
      let prev-h = query(selector(heading.where(level: 1)).before(here()))
      let ch-title = if prev-h.len() > 0 { prev-h.last().body } else { [] }
      grid(
        columns: (1fr, auto),
        align: (left + bottom, right + bottom),
        text(font: font-sans, size: 7.1pt, tracking: 0.8pt, fill: c-muted)[PROGRAMMING IN GÖDEL],
        text(font: font-serif, style: "italic", size: 8.2pt, fill: c-muted)[#ch-title],
      )
      v(3pt)
      line(length: 100%, stroke: 0.4pt + c-rule)
    }
  },
  footer: context {
    let pg = counter(page).get().first()
    if pg > 1 {
      line(length: 100%, stroke: 0.4pt + c-rule)
      v(4pt)
      grid(
        columns: (1fr, auto),
        align: (left + top, right + top),
        text(font: font-sans, size: 7.1pt, tracking: 0.3pt, fill: c-muted)[Programming in Gödel],
        text(font: font-sans, size: 8.0pt, weight: "bold", fill: c-indigo)[#pg],
      )
    }
  },
)

#set text(
  font: font-serif,
  size: 10.1pt,
  fill: c-ink,
  lang: "en",
)

#set par(
  leading: 0.64em,
  spacing: 0.90em,
  justify: true,
)

#set raw(
  syntaxes: "godel.sublime-syntax",
  theme: "godel.tmTheme",
)

#show raw.where(block: false): it => highlight(
  fill: rgb("#EEF2F8"),
  radius: 1.8pt,
  extent: 1.0pt,
  text(font: font-mono, size: 0.82em, fill: rgb("#172842"), it),
)

#show raw.where(block: true): it => {
  if it.lang == "cli" {
    block(
      width: 100%,
      fill: rgb("#162131"),
      stroke: 0.55pt + rgb("#2B3C56"),
      radius: 2.5pt,
      inset: (x: 9.5pt, y: 7pt),
      [
        #set text(font: font-mono, size: 7.45pt, fill: rgb("#E6EDF7"))
        #set par(leading: 0.50em, justify: false)
        #it
      ],
    )
  } else {
    it
  }
}

#show heading.where(level: 1): it => {
  set par(justify: false)
  set text(hyphenate: false)
  text(font: font-serif, size: 19.5pt, weight: "bold", fill: c-indigo, it.body)
}

#show heading.where(level: 2): it => {
  set par(justify: false)
  set text(hyphenate: false)
  block(above: 1.38em, below: 0.55em, sticky: true)[
    #text(font: font-sans, size: 11.2pt, weight: "bold", fill: c-indigo, it.body)
  ]
}

#show heading.where(level: 3): it => {
  set par(justify: false)
  set text(hyphenate: false)
  block(above: 1.0em, below: 0.42em, sticky: true)[
    #text(font: font-sans, size: 9.5pt, weight: "bold", fill: c-teal, it.body)
  ]
}

#include "ch00_front.typ"
#include "ch01_philosophy.typ"
#include "ch02_basics.typ"
#include "ch03_data.typ"
#include "ch04_ownership.typ"
#include "ch05_effects.typ"
#include "ch06_proofs.typ"
#include "ch07_generics_floats.typ"
#include "ch08_concurrency.typ"
#include "ch09_stdlib_parse_search.typ"
#include "ch10_stdlib_storage_wire.typ"
#include "ch11_gpu_deep_dive.typ"
#include "ch12_rtl_deep_dive.typ"
#include "ch13_systems_opt.typ"
#include "ch14_gkernel_gkvm.typ"
#include "ch15_next.typ"
#include "appendix_card.typ"
