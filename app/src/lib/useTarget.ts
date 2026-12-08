import { useMemo } from 'react'
import { URLS, useApi } from './api'
import { acctHistory, buildExps, buildsFor, concsOf, parseTargets, type EvolutionData, type Exp, type ForwardPassData, type Target } from './model'

export function useTargets() {
  const q = useApi<any>(URLS.targets, 15000)
  const targets = useMemo(() => {
    const parsed = parseTargets(q.data)
    return parsed.sort((a, b) => a.displayOrder - b.displayOrder)
  }, [q.data])
  return { ...q, targets, generated: q.data?.generated_at as string | undefined }
}

export function useRuns() {
  const q = useApi<any>(URLS.runs, 15000)
  return { ...q, runs: (q.data?.runs ?? []) as any[] }
}

/** Everything the model page needs for one target, read live. */
export function useTarget(t?: Target) {
  const rid = t?.runId
  const { runs } = useRuns()
  const run = useApi<any>(rid ? URLS.run(rid) : null, 30000)
  const me = runs.find((r) => r.id === rid)
  const parentId: string | undefined = run.data?.spec?.origin?.parent
  const parent = runs.find((r) => r.id === parentId)
  const sameWork = !!parent && !!me && parent.workload?.kind === me.workload?.kind && parent.workload?.isl === me.workload?.isl && parent.workload?.osl === me.workload?.osl
  const pid = sameWork ? parentId : undefined

  const pts = useApi<any>(rid ? URLS.stream(rid, 'points') : null, 30000)
  const gates = useApi<any>(rid ? URLS.stream(rid, 'gate') : null, 30000)
  const ppts = useApi<any>(pid ? URLS.stream(pid, 'points') : null, 0)
  const pgates = useApi<any>(pid ? URLS.stream(pid, 'gate') : null, 0)
  const acct = useApi<any>(rid ? URLS.stream(rid, 'accounting', 200) : null, 60000)
  const prof = useApi<any>(rid ? URLS.profiles(rid) : null, 120000)
  const fp = useApi<ForwardPassData>(t ? URLS.forwardPass(t.id) : null, 60000)
  const evo = useApi<EvolutionData>(t ? URLS.evolution(t.id) : null, 60000)
  const chain = useApi<any>(rid ? URLS.chain(rid) : null, 60000)

  const exps: Exp[] | undefined = useMemo(() => {
    if (!rid || !pts.data) return undefined
    const own = buildExps(rid, pts.data, gates.data)
    const older = pid && ppts.data ? buildExps(pid, ppts.data, pgates.data) : []
    return [...older, ...own]
  }, [rid, pid, pts.data, gates.data, ppts.data, pgates.data])

  const builds = useMemo(() => (t ? buildsFor(t, exps) : []), [t, exps])
  const concs = useMemo(() => (t ? concsOf(t, builds) : []), [t, builds])
  const history = useMemo(() => acctHistory(acct.data), [acct.data])

  return {
    run: run.data,
    runMeta: me,
    parent: pid ? parent : undefined,
    exps,
    builds,
    concs,
    history,
    profiles: (prof.data?.profiles ?? []) as any[],
    forwardPass: fp.data,
    forwardPassLoading: fp.loading,
    evolution: evo.data,
    evolutionLoading: evo.loading,
    chain: chain.data,
    loading: !!rid && (!run.data || !pts.data),
  }
}
export type TargetData = ReturnType<typeof useTarget>
