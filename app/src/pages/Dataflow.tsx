import type { ReactNode } from 'react'

/* Draws the dataflow graph of one kernel. The graph (nodes on a grid, edges with a route) comes from
   scripts/kernel_bench/ops.py; this file only turns it into boxes, arrows and labels. */

interface Node { id: string; kind: 'op' | 'io' | 'mem'; text: string; sub: string; c: number; r: number }
interface Edge { a: string; b: string; sym: string; shape: string; route: 'h' | 'v' | 'v2' | 'hv' | 'vh' | 'over' | 'under' }
export interface Graph { nodes: Node[]; edges: Edge[] }

const ROW = 88, OP_H = 48, MEM_H = 42, IO_H = 34
const NAME = 6.9, SUB = 5.9, MONO = 6.15          // average glyph widths in px at the sizes used below

export function Dataflow({ graph, ops }: { graph: Graph; ops: { id: string; name: string }[] }) {
  const step = (n: Node) => ops.findIndex((o) => o.id === n.id.split(':')[0])
  const width = (n: Node) => n.kind === 'op'
    ? Math.max(ops[step(n)].name.length * NAME + 42, n.sub.length * SUB + 22)
    : n.kind === 'mem' ? Math.max(n.text.length * NAME, n.sub.length * MONO) + 22 : Math.max(n.sub.length * MONO, 16)
  const height = (n: Node) => (n.kind === 'op' ? OP_H : n.kind === 'mem' ? MEM_H : IO_H)
  const at = Object.fromEntries(graph.nodes.map((n) => [n.id, n]))

  // Columns are as wide as their widest node; the gap after one fits the labels that sit in it.
  const cols = Math.max(...graph.nodes.map((n) => n.c)) + 1
  const colW = Array.from({ length: cols }, (_, c) => Math.max(...graph.nodes.filter((n) => n.c === c).map(width)))
  const gap = Array.from({ length: cols - 1 }, (_, c) => Math.max(34, ...graph.edges
    .filter((e) => e.route === 'h' && at[e.a].c === c && at[e.b].c === c + 1 && e.shape)
    .map((e) => e.shape.length * MONO + (at[e.a].r === at[e.b].r ? 24 : 58))))
  const mid = colW.map((w, c) => colW.slice(0, c).reduce((x, y, i) => x + y + gap[i], 0) + w / 2 + 2)

  const over = graph.edges.filter((e) => e.route === 'over'), under = graph.edges.filter((e) => e.route === 'under')
  const minR = Math.min(...graph.nodes.map((n) => n.r)), maxR = Math.max(...graph.nodes.map((n) => n.r))
  const top = 6 + over.length * 34, W = mid[cols - 1] + colW[cols - 1] / 2 + 4
  const H = top + (maxR - minR) * ROW + OP_H + under.length * 40 + 6
  const y = (n: Node) => top + (n.r - minR) * ROW + OP_H / 2
  const box = (n: Node) => { const w = width(n), h = height(n); return { l: mid[n.c] - w / 2, r: mid[n.c] + w / 2, t: y(n) - h / 2, b: y(n) + h / 2, x: mid[n.c], y: y(n) } }
  const lane = (n: Node) => graph.nodes.filter((m) => m.r === n.r)

  const wires = graph.edges.map((e, i): { d: string; label?: ReactNode; both?: boolean } => {
    const a = box(at[e.a]), b = box(at[e.b])
    const tag = (x: number, yy: number, anchor: 'middle' | 'start' = 'middle') => e.sym && (
      <g key={i} textAnchor={anchor}>
        <text x={x} y={yy - 7} className="sym">{e.sym}</text>
        <text x={x} y={yy + 14} className="shape">{e.shape}</text>
      </g>
    )
    if (e.route === 'v' || e.route === 'v2') {
      const down = a.y < b.y
      return { d: down ? `M${a.x} ${a.b + 2}V${b.t - 2}` : `M${a.x} ${a.t - 2}V${b.b + 2}`, both: e.route === 'v2' }
    }
    if (e.route === 'hv') return { d: `M${a.r + 1} ${a.y}H${b.x}V${a.y < b.y ? b.t - 2 : b.b + 2}`, label: tag((a.r + b.x) / 2, a.y) }
    if (e.route === 'vh') return { d: `M${a.x} ${a.y > b.y ? a.t - 2 : a.b + 2}V${b.y}H${b.l - 2}` }
    if (e.route === 'h') {
      if (a.y === b.y) return { d: `M${a.r + 1} ${a.y}H${b.l - 2}`, label: tag((a.r + b.l) / 2, a.y) }
      // A fork (several edges out of a) turns just after a; a join turns just before b. The label sits on the long part.
      const fork = graph.edges.filter((o) => o.route === 'h' && o.a === e.a).length > 1
      const x = fork ? mid[at[e.a].c] + colW[at[e.a].c] / 2 + 22 : mid[at[e.b].c] - colW[at[e.b].c] / 2 - 24
      return { d: `M${a.r + 1} ${a.y}H${x}V${b.y}H${b.l - 2}`, label: fork ? tag((x + b.l) / 2, b.y) : tag((a.r + x) / 2, a.y) }
    }
    // Around the row. The shorter hop runs closer to it, and hops that share a start or an end are offset.
    const group = e.route === 'over' ? over : under
    const rank = [...group].sort((p, q) => (at[p.b].c - at[p.a].c) - (at[q.b].c - at[q.a].c)).indexOf(e)
    const row = lane(at[e.a]).map(box), dx = 14 + rank * 14
    const yy = e.route === 'over' ? Math.min(...row.map((r) => r.t)) - 18 - rank * 34 : Math.max(...row.map((r) => r.b)) + 22 + rank * 34
    const [p, q] = e.route === 'over' ? [a.t - 2, b.t - 2] : [a.b + 2, b.b + 2]
    const x0 = a.x + dx, x1 = b.x - (group.length > 1 ? 0 : 14)
    return {
      d: `M${x0} ${p}V${yy}H${x1}V${q}`,
      label: <g key={i} textAnchor="middle"><text x={(x0 + x1) / 2} y={yy - 5} className="sym">{e.sym}<tspan className="shape" dx="7">{e.shape}</tspan></text></g>,
    }
  })

  return (
    <svg className="kb-graph" viewBox={`0 0 ${W} ${H}`} style={{ width: W, minWidth: Math.min(W, 760) }} role="img" aria-label={`Dataflow: ${ops.map((o) => o.name).join(', then ')}`}>
      <defs>
        <marker id="kb-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0.5 0.8L7.2 4L0.5 7.2z" /></marker>
      </defs>
      {wires.map((w, i) => <path key={i} d={w.d} className="wire" markerEnd="url(#kb-arrow)" markerStart={w.both ? 'url(#kb-arrow)' : undefined} />)}
      {wires.map((w) => w.label)}
      {graph.nodes.map((n) => {
        const k = box(n), s = step(n)
        if (n.kind === 'io') {
          return <g key={n.id} textAnchor="middle"><text x={k.x} y={k.y - 1} className="sym">{n.text}</text><text x={k.x} y={k.y + 13} className="shape">{n.sub}</text></g>
        }
        return (
          <g key={n.id} textAnchor="middle" className={n.kind}>
            <rect x={k.l} y={k.t} width={k.r - k.l} height={k.b - k.t} rx={n.kind === 'op' ? 5 : 0} />
            {n.kind === 'op' ? (
              <>
                <text x={k.x} y={k.y + (n.sub ? -3 : 4.5)} className="name"><tspan className="num">{s + 1}</tspan><tspan dx="6">{ops[s].name}</tspan></text>
                {n.sub && <text x={k.x} y={k.y + 13} className="sub">{n.sub}</text>}
              </>
            ) : (
              <><text x={k.x} y={k.y - 3} className="name">{n.text}</text><text x={k.x} y={k.y + 12} className="shape">{n.sub}</text></>
            )}
          </g>
        )
      })}
    </svg>
  )
}
