# Design direction

The owner, 2026-12-04 03:55: "the app also has to look the absolute best in the world. it shouldn't have claude taste --
that's very bad. It should be like apple, airbnb, and this aesthetics https://contralabs.com/frontierdesign/ came together.
It should be absolute simple, intuitive and design wise so mind blowing and brilliant that it is in line for app of the
year award as well. Strict requirement".

What we take from each reference, read on 2026-12-04 (computed styles and screenshots of the live pages, 1440 px; Apple's
Human Interface Guidelines, developer.apple.com/design/human-interface-guidelines).

## Apple (apple.com/iphone-17-pro, apple.com/macbook-pro; HIG: Typography, Layout, Color, Motion)

- **One idea per screen, said in one huge line.** The product page's headline is 80 px SF Pro Display, weight 600,
  tracking -1.2 px (-0.015 em), colour #1d1d1f on white; captions are 12-14 px SF Pro Text in #6e6e73. The jump from body
  to display is about 5x: hierarchy comes from size, not from boxes.
- **Neutrals carry the page; colour is earned.** Text #1d1d1f, secondary #6e6e73 / #86868b, tiles #f5f5f7 with large
  radii (about 28 px), one blue (#0071e3) for the action. Dark pages are true black with #f5f5f7 text.
- **Whitespace is the layout.** Sections are 96-160 px apart; the text column is short; nothing touches an edge.
- **One number, shown as a statement.** "Up to 22 hours" is a display-size number with a plain-language label under it,
  never a table cell.
- **Motion is quiet and physical** (HIG, Motion): short fades and rises that explain a change, and nothing moves for
  people who ask for reduced motion.
- Do: system font stack, tabular figures, large display sizes, generous spacing, one accent.
- Don't: borders around everything, more than one accent, decorative gradients, small dense type at the top.

## Airbnb (airbnb.com; its design language: friendly, rounded, human)

- **Plain words over jargon**: "Where / When / Who" instead of field names. Labels say what a person wants to know.
- **Rounded, touchable shapes** (pills and 12-16 px radii), one brand colour (Rausch, #FF385C) used only for the primary
  action, text #222222 at 14 px with 20 px line height.
- **Progressive disclosure**: the first screen answers the question; detail is one tap away, never on top.
- Do: friendly sentences, pill controls, one primary action, detail behind a tap.
- Don't: every field visible at once, codes and IDs in the copy.

## Contra Labs, Frontier Design Benchmark (contralabs.com/frontierdesign, its leaderboard)

- **Editorial calm**: a warm off-white page (#F4F4F2), near-black text (#0A0A0A), light display weights (h1 60 px, weight
  400, tracking -1.2 px; h2 44 px serif display), short paragraphs at 16-17 px.
- **Data as quiet bars**: the leaderboard is a ranked list, each row a name, a thin neutral bar and three monospace
  figures; hairline rules (rgb 43 43 41 / 5%) separate rows instead of card borders.
- **Monospace for metadata** (small caps-like labels, figures) and one electric blue for annotation boxes.
- **Pills in black** for navigation and the one call to action.
- Do: hairlines instead of boxes, mono for numbers and labels, ranked bars, warm neutrals, restraint.
- Don't: chart junk, coloured bars for every series, dashboards of equal-weight tiles.

## Our system

- **Type**: system stack (-apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", Arial); mono
  (ui-monospace, "SF Mono", Menlo) for labels and figures in lists. Scale: 96 / 64 / 40 / 28 / 21 / 17 / 15 / 13 / 11;
  display weights 600 with -0.03 em tracking at 64 px and above; body 400 at 17 px / 1.47.
- **Space**: an 8-point scale (8, 16, 24, 32, 48, 64, 96, 128); sections 96-128 px apart on desktop, 64 on a phone.
- **Colour**: light #FFFFFF page, #F5F5F7 surface, #1D1D1F text, #6E6E73 secondary, hairline rgba(0,0,0,.08); dark #000
  page, #1C1C1E surface, #F5F5F7 text, #A1A1A6 secondary. One accent, electric blue (#2F5BFF light, #6E8BFF dark), used
  for ours only. vLLM is always neutral grey. No red/green soup: a verdict is a word.
- **Motion**: rise-and-fade 600 ms, cubic-bezier(.2,.7,.2,1), staggered 60 ms; bars grow from zero; none with
  prefers-reduced-motion.
- **Components**: the hero answer (one number and one sentence), the comparison bar (ours against vLLM), the candidates
  bars (each setting against a vLLM line), the speed timeline, the source disclosure (every number's record, one tap away).

## What "Claude taste" is, so we never ship it

- Generic card grids: every fact in a bordered box of equal weight.
- Tables as the main view.
- Inline file paths, record numbers and commit hashes in the reading text.
- Badge soup: a coloured pill on every value.
- The default AI-dashboard look: KPI tiles, grey borders, small type, many colours.
- VS Code colours and monospace everywhere.
- Hedging prose and long labels where a word would do.

Every number still keeps its source: behind a disclosure, never inline. Nothing measured is deleted; it moves into quiet
disclosures.
