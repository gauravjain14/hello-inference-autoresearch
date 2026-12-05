// Arc Neon Autonomous ForgeMegakernel, v0->v4 Roofline, Parallelism Planner, Mid-State Oracle,
// Tractable Verification Ladder, Playbooks, and Self-Updating Rule Engine screen (/forge).
import { h, type Child } from '../dom';

type Any = Record<string, any>;

const pill = (tone: string, text: string) => h('span', { class: `pill ${tone}` }, text);
const fmtMs = (v: number | null | undefined) => (v == null ? '—' : v >= 100 ? `${Math.round(v)} ms` : `${Number(v).toFixed(2)} ms`);
const fmtPct = (v: number | null | undefined) => (v == null ? '—' : `${Number(v).toFixed(1)}%`);

const SUBSYSTEM_COLORS: Record<string, string> = {
  dense: '#2f5bff',
  moe: '#6f42c1',
  attention: '#0ea5e9',
  collectives: '#e67e22',
  hc_norms: '#1b7f3b',
  indexer: '#64748b',
};

const SUBSYSTEM_LABELS: Record<string, string> = {
  dense: 'Dense FP8',
  moe: 'MoE FP4',
  attention: 'Sparse MLA',
  collectives: 'Collectives',
  hc_norms: 'HC + Norms',
  indexer: 'Sparse Indexer',
};

async function fetchJson(url: string, init?: RequestInit): Promise<Any> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

export function forgeV2(root: HTMLElement): () => void {
  let model = 'deepseek-ai/DeepSeek-V4.1-Flash';
  let hw = 'H200';
  let gpus = 4;
  let interconnect = 'nvlink';
  let selectedBackend = 'agy';
  let autoRefresh = false;
  let alive = true;
  let timer: number | null = null;

  const renderLoading = () => {
    root.replaceChildren(
      h('div', { class: 'v2' },
        h('div', { class: 'screen' },
          h('div', { class: 'wrap' },
            h('p', { class: 'sub' }, 'Loading Arc · Neon Autonomous ForgeMegakernel & Roofline state…')))));
  };

  renderLoading();

  const render = async () => {
    let ov: Any;
    let par: Any;
    try {
      [ov, par] = await Promise.all([
        fetchJson(`/api/app/forge/overview?model=${encodeURIComponent(model)}&hw=${encodeURIComponent(hw)}&gpus=${gpus}&interconnect=${encodeURIComponent(interconnect)}`),
        fetchJson(`/api/app/forge/parallelism?model=${encodeURIComponent(model)}&hw=${encodeURIComponent(hw)}&gpus=${gpus}&interconnect=${encodeURIComponent(interconnect)}`),
      ]);
    } catch (err) {
      root.replaceChildren(
        h('div', { class: 'v2' },
          h('div', { class: 'screen' },
            h('div', { class: 'wrap' },
              h('div', { class: 'callout red' },
                h('h3', null, 'Forge API unavailable'),
                h('p', { class: 'sub' }, String(err)))))));
      return;
    }

    const stages: Any[] = ov.stages || [];
    const roof: Any = ov.roofline || {};
    const solB1: Any = roof.sol_b1 || {};
    const solB16: Any = roof.sol_b16 || {};
    const versions: Any[] = roof.versions || [];
    const forge: Any = ov.forge || {};
    const milestones: Any[] = forge.milestones || [];
    const proposals: Any[] = forge.proposals || [];
    const oracleHistory: Any[] = ov.oracle_history || [];
    const cycles: Any[] = ov.cycles || [];
    const playbooks: Any[] = ov.playbooks || [];
    const rules: Any[] = ov.rules || [];
    const auditLog: Any[] = ov.rule_audit_log || [];
    const ladder: Any = ov.verification_ladder || {};
    const backends: Record<string, string | null> = ov.backends || {};
    const activeBackends = Object.entries(backends).filter(([, p]) => Boolean(p)).map(([k]) => k);

    // Controls for interactive v0.5 Model, Hardware & Parallelism Explorer
    const modelSelect = h('select', {
      style: 'width:auto;min-width:210px',
      onchange: (e: Event) => {
        model = (e.target as HTMLSelectElement).value;
        void render();
      },
    }, ...(ov.models_supported || roof.models_supported || [model]).map((m: string) =>
      h('option', { value: m, selected: m === model }, m.split('/').pop() || m)));

    const hwSelect = h('select', {
      style: 'width:auto;min-width:130px',
      onchange: (e: Event) => {
        hw = (e.target as HTMLSelectElement).value;
        void render();
      },
    }, ...(roof.backends_supported || ['H200', 'H100', 'B200', 'MI300X', 'TPUv6e']).map((name: string) =>
      h('option', { value: name, selected: name === hw }, name)));

    const gpuSelect = h('select', {
      style: 'width:auto;min-width:110px',
      onchange: (e: Event) => {
        gpus = Number((e.target as HTMLSelectElement).value);
        if (gpus >= 16 && interconnect === 'nvlink') interconnect = 'nvlink72';
        if (gpus <= 8 && interconnect === 'nvlink72') interconnect = 'nvlink';
        void render();
      },
    }, ...[1, 4, 8, 16, 72].map((n) => h('option', { value: String(n), selected: n === gpus }, `${n} GPU${n === 1 ? '' : 's'}`)));

    const fabricSelect = h('select', {
      style: 'width:auto;min-width:140px',
      onchange: (e: Event) => {
        interconnect = (e.target as HTMLSelectElement).value;
        void render();
      },
    },
      h('option', { value: 'nvlink', selected: interconnect === 'nvlink' }, 'NVLink (intra-node)'),
      h('option', { value: 'nvlink72', selected: interconnect === 'nvlink72' }, 'NVLink-72 (rack)'),
      h('option', { value: 'pcie', selected: interconnect === 'pcie' }, 'PCIe Gen5'));

    const backendSelect = h('select', {
      style: 'width:auto;min-width:110px',
      onchange: (e: Event) => {
        selectedBackend = (e.target as HTMLSelectElement).value;
      },
    },
      ...(activeBackends.length ? activeBackends : ['agy', 'codex', 'claude']).map((b) =>
        h('option', { value: b, selected: b === selectedBackend }, `agent: ${b}`)));

    // Brief & Live Cycle Launch box
    const briefBox = h('div', { style: 'margin-top:16px' });
    const launchCycle = async (proposalId: string) => {
      briefBox.replaceChildren(h('div', { class: 'callout' }, `Launching autonomous ${selectedBackend} agent on ${proposalId} in isolated git worktree…`));
      try {
        const res = await fetchJson('/api/app/forge/run-cycle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ proposal: proposalId, backend: selectedBackend, setting: 'neon-tp4-v7', max_attempts: 1 }),
        });
        briefBox.replaceChildren(
          h('div', { class: 'callout' },
            pill('blue', 'RUNNING'),
            ' ',
            h('strong', null, `Autonomous ${selectedBackend} cycle started: ${res.cycle?.cycle_id || proposalId}`),
            h('p', { class: 'sub', style: 'margin:6px 0 0' }, 'Working inside an isolated git worktree with automatic Tier-0 verification. Click Refresh Live State or enable Auto 10s to watch progress.')));
        void render();
      } catch (e) {
        briefBox.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };
    const loadBrief = async (proposalId: string) => {
      briefBox.replaceChildren(h('p', { class: 'sub' }, `Generating autonomous Forge brief for ${proposalId}…`));
      try {
        const res = await fetchJson(`/api/app/forge/brief?proposal=${encodeURIComponent(proposalId)}&hw=${encodeURIComponent(hw)}`);
        briefBox.replaceChildren(
          h('div', { class: 'card' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:10px' },
              h('h3', { style: 'margin:0' }, `Autonomous Agent Brief · ${proposalId}`),
              h('button', {
                class: 'btn sm',
                onclick: () => briefBox.replaceChildren(),
              }, 'Close')),
            h('pre', { style: 'max-height:360px;white-space:pre-wrap' }, res.brief || '')));
      } catch (e) {
        briefBox.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };

    // Interactive Rule Engine KB Regression-Replay Tester
    const ruleTestOut = h('div', { style: 'margin-top:12px' });
    const testRule = async (ruleId: string, newValue: unknown, label: string) => {
      ruleTestOut.replaceChildren(h('p', { class: 'sub' }, `Replaying 248-entry KB against ${label}…`));
      try {
        const res = await fetchJson('/api/app/forge/rules/test', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ rule_id: ruleId, new_value: newValue, apply: false }),
        });
        const gate = res.gate || {};
        const passed = Boolean(gate.passed);
        const conflicts: Any[] = gate.conflicts || [];
        ruleTestOut.replaceChildren(
          h('div', { class: `callout ${passed ? '' : 'red'}` },
            h('div', { style: 'display:flex;gap:10px;align-items:center;margin-bottom:6px' },
              pill(passed ? 'green' : 'red', passed ? 'GATE PASSED (<1s KB Replay)' : `BLOCKED BY KB REPLAY (${conflicts.length} conflict${conflicts.length === 1 ? '' : 's'})`),
              h('strong', null, label)),
            h('p', { class: 'sub', style: 'margin:4px 0 0' },
              passed
                ? `Checked ${gate.checked_kb_entries ?? 0} verified KB records in <1s — zero regressions detected.`
                : conflicts.map((c) => `[${c.id}] ${c.claim}`).join(' · '))));
      } catch (e) {
        ruleTestOut.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };

    // Stacked Roofline SoL breakdown bar for b=16
    const b16Subs: Any = solB16.subsystems || {};
    const b16Total = Number(solB16.total_sol_ms || 1);
    const solStack = h('div', { class: 'stack' },
      ...Object.entries(b16Subs).map(([k, v]: [string, any]) => {
        const pct = Math.max(1.5, (Number(v.sol_ms || 0) / b16Total) * 100);
        return h('div', {
          style: `width:${pct.toFixed(1)}%;background:${SUBSYSTEM_COLORS[k] || '#888'}`,
          title: `${SUBSYSTEM_LABELS[k] || k}: ${v.sol_ms} ms (${v.bound})`,
        });
      }));
    const solLegend = h('div', { class: 'legend', style: 'flex-wrap:wrap' },
      ...Object.entries(b16Subs).map(([k, v]: [string, any]) =>
        h('span', null,
          h('i', { style: `background:${SUBSYSTEM_COLORS[k] || '#888'}` }),
          `${SUBSYSTEM_LABELS[k] || k}: ${v.sol_ms} ms`)));

    // Header Hero
    const hero = h('section', { style: 'padding-top:8px' },
      h('div', { style: 'display:flex;justify-content:space-between;align-items:flex-start;gap:20px;flex-wrap:wrap' },
        h('div', null,
          h('div', { class: 'eyebrow' }, 'Arc · Neon Autonomous Inference Autoresearcher'),
          h('h1', null, 'ForgeMegakernel & Speed-of-Light Roofline'),
          h('p', { class: 'lede' },
            'Hardware-agnostic v0 → v4 iterative optimization against first-principles Speed-of-Light floors, gated by a 4-tier tractable verification ladder, independent Mid-State Oracle, and self-updating KB rule engine.')),
        h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' },
          h('a', { class: 'btn primary', href: '/deepseek-comparison.html', target: '_blank', rel: 'noopener' }, 'Neon vs Opus Comparison ↗'),
          h('button', {
            class: `btn ${autoRefresh ? 'blue' : ''}`,
            onclick: () => {
              autoRefresh = !autoRefresh;
              if (timer != null) { window.clearInterval(timer); timer = null; }
              if (autoRefresh) timer = window.setInterval(() => void render(), 10_000);
              void render();
            },
          }, autoRefresh ? 'Auto 10s: ON' : 'Auto 10s: OFF'),
          h('button', { class: 'btn', onclick: () => void render() }, 'Refresh Live State'))),
      h('div', { class: 'kv' },
        h('div', null, h('b', null, fmtMs(solB1.total_sol_ms)), h('span', null, `${hw} b=1 SoL Floor`)),
        h('div', null, h('b', null, fmtMs(solB16.total_sol_ms)), h('span', null, `${hw} b=16 SoL Floor`)),
        h('div', null, h('b', null, `${forge.total_recoverable_ms_b16 ?? 0} ms`), h('span', null, 'Auto-Discovered b=16 Gap')),
        h('div', null, h('b', null, `${forge.total_calls_eliminable ?? 0}`), h('span', null, 'Eliminable Launches / Step')),
        h('div', null, h('b', null, `${playbooks.length} / ${rules.length}`), h('span', null, 'Playbooks / Active Rules')),
        h('div', null, h('b', null, activeBackends.length ? activeBackends.join(', ') : 'none'), h('span', null, 'Autonomous Agent Backends'))));

    // Section 1: Version Principles Spine (v0 -> v4)
    const secStages = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v0 → v4'), 'Version Principles Lifecycle'),
      h('p', { class: 'sub' }, 'Every optimization obeys the strict recursive version progression — never skipping profiling, never wasting hours on unscreened runs, never rewriting already-optimal kernels from scratch.'),
      h('div', { class: 'grid3', style: 'margin-top:16px' },
        ...stages.map((st) => {
          const tone = st.state === 'done' ? 'green' : st.state === 'active' ? 'blue' : 'amber';
          return h('div', { class: 'card' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:8px' },
              h('strong', { style: 'font-size:15px' }, `${st.version} · ${st.title}`),
              pill(tone, String(st.state || 'pending').replace('_', ' '))),
            h('p', { class: 'sub', style: 'margin:0' }, st.summary || ''));
        })));

    // Section 2: Interactive v0.5 Speed-of-Light Roofline & Multi-Axis Parallelism Planner
    const secRoof = h('section', null,
      h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap' },
        h('div', null,
          h('h2', null, h('span', { class: 'stage' }, 'v0.5'), 'Hardware-Agnostic Speed-of-Light & Multi-Axis Parallelism'),
          h('p', { class: 'sub' }, `First-principles roofline + TP / CP / SP / DP-Attn / EP / Wide-EP / Deep-EP planner for ${par.hardware} (${par.interconnect}).`)),
        h('div', { class: 'ctl' }, modelSelect, hwSelect, gpuSelect, fabricSelect)),
      h('div', { class: 'card', style: 'margin-top:16px' },
        h('h3', null, `${hw} Decode b=16 Speed-of-Light Breakdown (${fmtMs(solB16.total_sol_ms)} Physical Floor)`),
        solStack,
        solLegend),
      h('div', { class: 'grid2', style: 'margin-top:18px' },
        // Left: Version Convergence vs SoL
        h('div', { class: 'card' },
          h('h3', null, `Version Convergence vs ${hw} Speed-of-Light`),
          h('table', null,
            h('thead', null,
              h('tr', null,
                h('th', null, 'Version'),
                h('th', { class: 'n' }, 'b=1 ms'),
                h('th', { class: 'n' }, 'b=1 %SoL'),
                h('th', { class: 'n' }, 'b=16 ms'),
                h('th', { class: 'n' }, 'b=16 %SoL'))),
            h('tbody', null,
              ...versions.map((v) =>
                h('tr', null,
                  h('td', null, h('strong', null, v.version)),
                  h('td', { class: 'n' }, fmtMs(v.b1?.measured_ms)),
                  h('td', { class: 'n' }, pill(Number(v.b1?.sol_efficiency_pct) >= 35 ? 'green' : 'grey', fmtPct(v.b1?.sol_efficiency_pct))),
                  h('td', { class: 'n' }, fmtMs(v.b16?.measured_ms)),
                  h('td', { class: 'n' }, pill(Number(v.b16?.sol_efficiency_pct) >= 55 ? 'blue' : 'grey', fmtPct(v.b16?.sol_efficiency_pct)))))))),
        // Right: Multi-Axis Parallelism Candidates
        h('div', { class: 'card' },
          h('h3', null, `Parallelism Ranking (${gpus}× ${hw} · ${interconnect})`),
          h('table', null,
            h('thead', null,
              h('tr', null,
                h('th', null, 'Layout'),
                h('th', { class: 'n' }, 'b=1 SoL'),
                h('th', { class: 'n' }, 'b=16 SoL'),
                h('th', { class: 'n' }, 'Comm16'),
                h('th', { class: 'n' }, 'Prefill'))),
            h('tbody', null,
              ...(par.candidates || []).map((c: Any, idx: number) =>
                h('tr', null,
                  h('td', null,
                    h('strong', null, c.label),
                    idx === 0 ? h('span', { style: 'margin-left:6px' }, pill('green', 'Winner')) : null,
                    h('div', { class: 'muted', style: 'font-size:12px;margin-top:3px' }, c.reasoning || '')),
                  h('td', { class: 'n' }, fmtMs(c.b1_sol_ms)),
                  h('td', { class: 'n' }, fmtMs(c.b16_sol_ms)),
                  h('td', { class: 'n' }, fmtMs(c.decode_comm_b16_ms)),
                  h('td', { class: 'n' }, fmtMs(c.prefill_chunk_floor_ms)))))))));

    // Section 3: ForgeMegakernel 10-Milestone Tracker + CUPTI Fusion Queue
    const secForge = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v2 / v3'), 'ForgeMegakernel (arXiv:2609.12379) & Auto-Discovered CUPTI Gaps'),
      h('p', { class: 'sub' }, 'Progressive 10-milestone path from isolated kernels to fused NVLink collective-compute and persistent decode queues. Click any open gap to inspect its live autonomous coding-agent brief.'),
      h('div', { class: 'grid2', style: 'margin-top:16px' },
        h('div', { class: 'card' },
          h('h3', null, `10 Progressive Milestones (M1 → M10 · ${forge.milestones_done ?? 0}/${forge.milestones_total ?? 10} Done)`),
          h('p', { class: 'muted', style: 'font-size:12px;margin:0 0 8px' }, `Auto-synthesized for ${model.split('/').pop()} on ${gpus}× ${hw} (${par.recommended?.label || interconnect})`),
          h('table', null,
            h('thead', null, h('tr', null, h('th', null, 'ID'), h('th', null, 'Milestone'), h('th', { class: 'n' }, 'Status'))),
            h('tbody', null,
              ...milestones.map((m) => {
                const isDone = Boolean(m.done) || m.state === 'done';
                const isPart = Boolean(m.partial) || m.state === 'in_progress';
                return h('tr', null,
                  h('td', null, h('code', null, m.id)),
                  h('td', null, h('strong', null, m.name), h('div', { class: 'muted', style: 'font-size:12px;margin-top:2px' }, m.goal || m.description || '')),
                  h('td', { class: 'n' }, pill(isDone ? 'green' : isPart ? 'amber' : 'grey', isDone ? 'Done' : isPart ? 'Partial' : 'Open')));
              })))),
        h('div', { class: 'card' },
          h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px' },
            h('h3', { style: 'margin:0' }, `Open CUPTI Fusion Proposals (${proposals.length})`),
            backendSelect),
          h('table', null,
            h('thead', null, h('tr', null, h('th', null, 'Target'), h('th', { class: 'n' }, 'Est Save'), h('th', { class: 'n' }, 'Launches'), h('th', { class: 'n' }, 'Action'))),
            h('tbody', null,
              ...proposals.map((p) =>
                h('tr', null,
                  h('td', null,
                    pill('blue', p.milestone),
                    ' ',
                    h('strong', null, p.title),
                    h('div', { class: 'muted', style: 'font-size:12px;margin-top:3px' }, p.mechanism || '')),
                  h('td', { class: 'n pos' }, `-${Number(p.est_save_ms || 0).toFixed(2)} ms`),
                  h('td', { class: 'n' }, `-${p.calls_eliminated ?? 0}`),
                  h('td', { class: 'n', style: 'white-space:nowrap' },
                    h('button', { class: 'btn sm', style: 'margin-right:6px', onclick: () => void loadBrief(p.proposal_id) }, 'Brief'),
                    h('button', { class: 'btn sm blue', onclick: () => void launchCycle(p.proposal_id) }, 'Run')))))))),
      briefBox);

    // Section 4: Independent Mid-State Oracle Verdicts (Real H200 Measurements)
    const secOracle = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Tier 1'), 'Independent Mid-State Test Oracle Verdicts'),
      h('p', { class: 'sub' }, 'Every candidate kernel or megakernel must clear isolated H200 accuracy, CUDA graph bit-equality (`graph_eq`), latency speedup, and HBM MBU% in ~30s before consuming 4-GPU full-model runs.'),
      oracleHistory.length === 0
        ? h('div', { class: 'callout', style: 'margin-top:14px' }, 'No Tier-1 Mid-State Oracle verdicts recorded yet — running on H200 now.')
        : h('div', { style: 'display:flex;flex-direction:column;gap:16px;margin-top:14px' },
            ...oracleHistory.slice(0, 5).map((v) =>
              h('div', { class: 'card' },
                h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px' },
                  h('div', null,
                    h('strong', { style: 'font-size:16px' }, v.candidate_id),
                    ' ',
                    pill(v.passed ? 'green' : 'red', v.passed ? 'ORACLE PASS' : String(v.decision || 'REJECT').toUpperCase())),
                  h('div', { class: 'muted', style: 'font-size:13px' },
                    `Geomean ${Number(v.geomean_speedup || 0).toFixed(2)}× · Saved ${Number(v.total_saved_us || 0).toFixed(1)} µs · Mean MBU ${fmtPct(v.mean_mbu_pct)}`)),
                h('table', null,
                  h('thead', null,
                    h('tr', null,
                      h('th', null, 'Check'),
                      h('th', { class: 'n' }, 'Base µs'),
                      h('th', { class: 'n' }, 'Cand µs'),
                      h('th', { class: 'n' }, 'Speedup'),
                      h('th', { class: 'n' }, 'H200 MBU'),
                      h('th', { class: 'n' }, 'Max Diff'),
                      h('th', { class: 'n' }, 'Graph Eq'))),
                  h('tbody', null,
                    ...(v.checks || []).map((c: Any) =>
                      h('tr', null,
                        h('td', null, h('code', null, c.name), c.notes ? h('div', { class: 'muted', style: 'font-size:11.5px' }, c.notes) : null),
                        h('td', { class: 'n' }, Number(c.baseline_us || 0).toFixed(1)),
                        h('td', { class: 'n' }, Number(c.candidate_us || 0).toFixed(1)),
                        h('td', { class: 'n ' + (Number(c.speedup || 0) >= 1.03 ? 'pos' : '') }, `${Number(c.speedup || 0).toFixed(2)}×`),
                        h('td', { class: 'n' }, fmtPct(c.mbu_pct)),
                        h('td', { class: 'n' }, c.bit_exact ? pill('green', '0 ULP') : Number(c.max_abs_diff || 0).toExponential(1)),
                        h('td', { class: 'n' }, pill(c.graph_eq && c.replay_self_eq ? 'green' : 'red', c.graph_eq && c.replay_self_eq ? 'Exact' : 'Fail'))))))))));

    // Section 4b: Live Autonomous Forge Coding-Agent Cycles
    const secCycles = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Autonomous'), 'Live Coding-Agent Forge Cycles (Isolated Git Worktrees)'),
      h('p', { class: 'sub' }, 'Headless coding agents (agy / codex / claude) independently synthesize kernel diffs in isolated worktrees, pass Tier-0 & Tier-1 Oracle checks, and self-debug failures before touching main.'),
      cycles.length === 0
        ? h('div', { class: 'callout', style: 'margin-top:14px' }, 'No autonomous agent cycles executed yet.')
        : h('div', { class: 'card', style: 'margin-top:14px' },
            h('table', null,
              h('thead', null,
                h('tr', null,
                  h('th', null, 'Cycle ID'),
                  h('th', null, 'Proposal / Milestone'),
                  h('th', null, 'Backend'),
                  h('th', { class: 'n' }, 'Attempts / Diff'),
                  h('th', { class: 'n' }, 'Status'))),
              h('tbody', null,
                ...cycles.map((cy: Any) => {
                  const atts: Any[] = cy.attempts || [];
                  const diffLines = atts.reduce((acc, a) => Math.max(acc, Number(a.diff_lines || 0)), 0);
                  const tone = cy.status === 'oracle_passed' || cy.status === 'tier0_passed' ? 'green' : cy.status === 'running' ? 'blue' : cy.status === 'dry_run_ready' ? 'grey' : 'red';
                  return h('tr', null,
                    h('td', null, h('code', null, cy.cycle_id), cy.branch ? h('div', { class: 'muted', style: 'font-size:11.5px' }, cy.branch) : null),
                    h('td', null, pill('blue', cy.milestone || 'M?'), ' ', h('strong', null, cy.proposal_id)),
                    h('td', null, h('code', null, cy.backend || 'auto')),
                    h('td', { class: 'n' }, cy.dry_run ? 'dry-run' : `${atts.length} att · ${diffLines} diff lines`),
                    h('td', { class: 'n' }, pill(tone, String(cy.status || 'unknown').replace(/_/g, ' '))));
                })))));

    // Section 5: 4-Tier Tractable Verification Ladder + 8 Reusable Optimization Playbooks
    const secLadderPlaybooks = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Tractability'), '4-Tier Verification Ladder & Encoded Optimization Playbooks'),
      h('div', { class: 'grid2', style: 'margin-top:16px' },
        h('div', { class: 'card' },
          h('h3', null, '4-Tier Verification Ladder (Zero Wasted GPU Hours)'),
          h('table', null,
            h('thead', null, h('tr', null, h('th', null, 'Tier'), h('th', null, 'Budget'), h('th', null, 'Purpose & Gate'))),
            h('tbody', null,
              ...(ladder.tiers || []).map((t: Any) =>
                h('tr', null,
                  h('td', null, pill(t.tier === 3 ? 'amber' : 'blue', `Tier ${t.tier}`)),
                  h('td', null, `${t.max_wall_s}s · ${t.gpus} GPU`),
                  h('td', null, h('strong', null, t.name), h('div', { class: 'muted', style: 'font-size:12px' }, t.pass_criteria))))))),
        h('div', { class: 'card' },
          h('h3', null, `Reusable Optimization Playbooks (${playbooks.length})`),
          h('p', { class: 'sub', style: 'margin-bottom:10px' }, 'Proven methods captured directly from DeepSeek optimization so Arc never starts from scratch on new models or GPUs.'),
          h('div', { style: 'max-height:320px;overflow:auto;display:flex;flex-direction:column;gap:10px' },
            ...playbooks.map((pb) =>
              h('div', { style: 'border-top:1px solid var(--line);padding-top:8px' },
                h('div', null, pill('grey', pb.stage), ' ', h('strong', null, pb.pattern)),
                h('div', { class: 'muted', style: 'font-size:12px;margin-top:3px' }, `Proven: ${pb.proven_result}`)))))));

    // Section 6: Self-Updating Declarative Rule Engine & KB Replay Gate
    const secRules = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v4'), 'Self-Updating Rule Engine & Targeted KB Regression-Replay Gate'),
      h('p', { class: 'sub' }, 'Arc inspects and evolves its own engineering rules without re-running the world — every proposed rule update is replayed against all 248 hash-chained KB findings in <1s.'),
      h('div', { class: 'ctl', style: 'margin-top:14px' },
        h('button', { class: 'btn sm', onclick: () => void testRule('min_prefill_chunk_floor', 2048, 'min_prefill_chunk_floor = 2048 (known TTFT regression)') }, 'Test Unsafe Rule: chunk=2048'),
        h('button', { class: 'btn sm', onclick: () => void testRule('forbid_eager_mixed_steps_without_captured_graphs', false, 'disable eager mixed-step guard (known 140ms stall)') }, 'Test Unsafe Rule: allow eager mixed-step'),
        h('button', { class: 'btn sm blue', onclick: () => void testRule('min_prefill_chunk_floor', 4096, 'min_prefill_chunk_floor = 4096 (safe)') }, 'Test Safe Rule: chunk=4096')),
      ruleTestOut,
      h('div', { class: 'card', style: 'margin-top:16px' },
        h('table', null,
          h('thead', null, h('tr', null, h('th', null, 'Rule ID'), h('th', null, 'Value'), h('th', null, 'Description'), h('th', { class: 'n' }, 'Ver'))),
          h('tbody', null,
            ...rules.map((r) =>
              h('tr', null,
                h('td', null, h('code', null, r.rule_id)),
                h('td', null, h('code', null, typeof r.value === 'object' ? JSON.stringify(r.value) : String(r.value))),
                h('td', null, r.description || ''),
                h('td', { class: 'n' }, pill('green', `v${r.version}`))))))),
      auditLog.length > 0
        ? h('p', { class: 'details' }, `Rule audit log: ${auditLog.length} recorded transition(s).`)
        : null);

    if (!alive) return;
    const content: Child[] = [hero, secStages, secRoof, secForge, secOracle, secCycles, secLadderPlaybooks, secRules];
    root.replaceChildren(
      h('div', { class: 'v2' },
        h('div', { class: 'screen' },
          h('div', { class: 'wrap' }, ...content))));
  };

  void render();
  return () => {
    alive = false;
    if (timer != null) window.clearInterval(timer);
  };
}
