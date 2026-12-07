// Arc Neon Autonomous ForgeMegakernel, v0->v4 Roofline, Parallelism Planner, Mid-State Oracle,
// Tractable Verification Ladder, Kernel Factory Contribution Flow, Playbooks & Rule Engine (/forge).
import { h, type Child } from '../dom';

type Any = Record<string, any>;
type ForgeTab = 'overview' | 'milestones' | 'factory' | 'rules';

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
  attention: 'Attention / MLA',
  collectives: 'Collectives',
  hc_norms: 'HC + Norms',
  indexer: 'Sparse Indexer',
};

async function fetchJson(url: string, init?: RequestInit): Promise<Any> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const d = await res.json();
      if (d?.detail) msg = String(d.detail);
    } catch { /* keep HTTP status */ }
    throw new Error(msg);
  }
  return res.json();
}

export function forgeV2(root: HTMLElement): () => void {
  const qs = new URLSearchParams(window.location.search);
  let model = qs.get('model') || 'deepseek-ai/DeepSeek-V4.1-Flash';
  let hw = qs.get('hw') || 'H200';
  let gpus = Number(qs.get('gpus') || 4) || 4;
  let interconnect = qs.get('interconnect') || (gpus >= 16 ? 'nvlink72' : 'nvlink');
  let selectedBackend = 'claude';
  let activeTab: ForgeTab = 'overview';
  let autoRefresh = false;
  let hfInputVal = '';
  let hfStatusMsg = '';
  let alive = true;
  let timer: number | null = null;
  const keptPrivate = new Set<string>();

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
                h('h3', null, 'Forge API error'),
                h('p', { class: 'sub' }, String(err)),
                h('button', { class: 'btn sm', style: 'margin-top:10px', onclick: () => { model = 'deepseek-ai/DeepSeek-V4.1-Flash'; void render(); } }, 'Reset to DeepSeek-V4.1-Flash'))))));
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
    const factory: Any[] = ov.kernel_factory || [];
    const playbooks: Any[] = ov.playbooks || [];
    const rules: Any[] = ov.rules || [];
    const auditLog: Any[] = ov.rule_audit_log || [];
    const ladder: Any = ov.verification_ladder || {};
    const backends: Record<string, string | null> = ov.backends || {};
    const activeBackends = Object.entries(backends).filter(([, p]) => Boolean(p)).map(([k]) => k);
    if (activeBackends.length && !activeBackends.includes(selectedBackend)) {
      selectedBackend = activeBackends.includes('claude') ? 'claude' : activeBackends[0];
    }

    // Live Arbitrary HuggingFace Model Importer
    const hfInput = h('input', {
      type: 'text',
      class: 'forge-hf-input',
      placeholder: 'Try any HuggingFace model (e.g. mistralai/Mistral-Small-24B-Instruct-2501)…',
      value: hfInputVal,
      oninput: (e: Event) => { hfInputVal = (e.target as HTMLInputElement).value; },
      onkeydown: (e: KeyboardEvent) => { if (e.key === 'Enter') void registerHf(); },
    }) as HTMLInputElement;
    const hfMsgEl = h('span', { class: 'muted', style: 'font-size:12px' }, hfStatusMsg);
    const registerHf = async () => {
      const target = hfInputVal.trim();
      if (!target.includes('/')) {
        hfStatusMsg = 'Enter a HuggingFace repo ID like organisation/model';
        hfMsgEl.textContent = hfStatusMsg;
        return;
      }
      hfStatusMsg = `Fetching ${target}/config.json & synthesizing v0.5 SoL + M1→M10…`;
      hfMsgEl.textContent = hfStatusMsg;
      try {
        await fetchJson('/api/app/forge/register-model', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: target, hw, gpus, interconnect }),
        });
        model = target;
        hfStatusMsg = `Loaded ${target.split('/').pop()} from HuggingFace`;
        hfInputVal = '';
        void render();
      } catch (e) {
        hfStatusMsg = `Could not load ${target}: ${(e as Error).message}`;
        hfMsgEl.textContent = hfStatusMsg;
      }
    };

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
      style: 'width:auto;min-width:120px',
      onchange: (e: Event) => {
        hw = (e.target as HTMLSelectElement).value;
        void render();
      },
    }, ...(roof.backends_supported || ['H200', 'H100', 'B200', 'MI300X', 'TPUv6e']).map((name: string) =>
      h('option', { value: name, selected: name === hw }, name)));

    const gpuSelect = h('select', {
      style: 'width:auto;min-width:105px',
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
      style: 'width:auto;min-width:120px',
      onchange: (e: Event) => {
        selectedBackend = (e.target as HTMLSelectElement).value;
      },
    },
      ...(activeBackends.length ? activeBackends : ['claude', 'codex', 'agy']).map((b) =>
        h('option', { value: b, selected: b === selectedBackend }, `agent: ${b}`)));

    const activeSetting = String(forge.setting || 'neon-tp4-v8');
    const loops: Any[] = ov.loops || [];
    // Brief & Live Cycle Launch box
    const briefBox = h('div', { style: 'margin-top:16px' });
    const launchLoop = async () => {
      briefBox.replaceChildren(h('div', { class: 'callout' }, `Starting hands-free autonomous Forge loop (${selectedBackend}) on ${activeSetting}…`));
      try {
        const res = await fetchJson('/api/app/forge/loop/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ setting: activeSetting, model, hw, backend: selectedBackend, max_rounds: 3, run_oracle: true, contribute_policy: 'ask' }),
        });
        briefBox.replaceChildren(
          h('div', { class: 'callout' },
            pill('blue', 'LOOP RUNNING'),
            ' ',
            h('strong', null, `Hands-free Forge loop started (pid ${res.pid || 'sync'}) on ${activeSetting}`),
            h('p', { class: 'sub', style: 'margin:6px 0 0' }, 'Autonomously cycling: CUPTI anomaly diagnosis → isolated worktree coding → Tier-0 → Tier-1 H200 CUDA-Graph Oracle → promotion & next setting synthesis.')));
        void render();
      } catch (e) {
        briefBox.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };
    const launchCycle = async (proposalId: string) => {
      briefBox.replaceChildren(h('div', { class: 'callout' }, `Launching autonomous ${selectedBackend} agent on ${proposalId} in isolated git worktree…`));
      try {
        const res = await fetchJson('/api/app/forge/run-cycle', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ proposal: proposalId, backend: selectedBackend, setting: activeSetting, max_attempts: 1 }),
        });
        briefBox.replaceChildren(
          h('div', { class: 'callout' },
            pill('blue', 'RUNNING'),
            ' ',
            h('strong', null, `Autonomous ${selectedBackend} cycle started: ${res.cycle?.cycle_id || proposalId}`),
            h('p', { class: 'sub', style: 'margin:6px 0 0' }, 'Working inside an isolated git worktree with automatic Tier-0 verification. Switch to Oracle & Kernel Factory or enable Auto 10s to inspect its diff and choose whether to contribute it to main.')));
        void render();
      } catch (e) {
        briefBox.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };
    const loadBrief = async (proposalId: string) => {
      briefBox.replaceChildren(h('p', { class: 'sub' }, `Generating autonomous Forge brief for ${proposalId}…`));
      try {
        const res = await fetchJson(`/api/app/forge/brief?proposal=${encodeURIComponent(proposalId)}&hw=${encodeURIComponent(hw)}&setting=${encodeURIComponent(activeSetting)}`);
        briefBox.replaceChildren(
          h('div', { class: 'card' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:10px' },
              h('h3', { style: 'margin:0' }, `Autonomous Agent Brief · ${proposalId}`),
              h('button', { class: 'btn sm', onclick: () => briefBox.replaceChildren() }, 'Close')),
            h('pre', { style: 'max-height:360px;white-space:pre-wrap' }, res.brief || '')));
      } catch (e) {
        briefBox.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };

    // Autonomous Cycle Diff / Log Drawer + Contribute to Main (Kernel Factory) flow
    const cycleInspector = h('div', { style: 'margin-top:16px' });
    const inspectCycle = async (cycleId: string) => {
      cycleInspector.replaceChildren(h('p', { class: 'sub' }, `Loading diff & agent trace for ${cycleId}…`));
      try {
        const res = await fetchJson(`/api/app/forge/cycle-diff?cycle_id=${encodeURIComponent(cycleId)}`);
        const cy = res.cycle || {};
        const hasDiff = Boolean((res.diff || '').trim());
        const canContribute = hasDiff && !cy.promoted && !keptPrivate.has(cycleId);
        cycleInspector.replaceChildren(
          h('div', { class: 'card' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px' },
              h('div', null,
                h('h3', { style: 'margin:0' }, `Agent Worktree Artifact · ${cycleId}`),
                h('div', { class: 'muted', style: 'font-size:12px' }, `${cy.proposal_id || ''} · ${cy.backend || ''} · ${cy.status || ''}`)),
              h('button', { class: 'btn sm', onclick: () => cycleInspector.replaceChildren() }, 'Close')),
            canContribute
              ? h('div', { class: 'callout', style: 'margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap' },
                  h('div', null,
                    h('strong', null, 'Do you want to contribute this verified kernel to `main` (Arc Kernel Factory)?'),
                    h('div', { class: 'sub', style: 'margin:4px 0 0' }, 'Contributing strengthens the shared Kernel Factory & KB for future models after automatic Tier-0 re-verification (auto-reverts on any regression).')),
                  h('div', { class: 'ctl' },
                    h('button', {
                      class: 'btn sm primary',
                      onclick: () => void contributeCycle(cycleId),
                    }, 'Contribute to main (Kernel Factory)'),
                    h('button', {
                      class: 'btn sm',
                      onclick: () => { keptPrivate.add(cycleId); void inspectCycle(cycleId); },
                    }, 'Keep private in workspace')))
              : null,
            cy.promoted
              ? h('div', { class: 'callout', style: 'margin-bottom:12px' }, pill('green', 'IN MAIN · KERNEL FACTORY'), ' This verified patch has been contributed to main and indexed in the Kernel Factory.')
              : null,
            keptPrivate.has(cycleId) && !cy.promoted
              ? h('div', { class: 'callout', style: 'margin-bottom:12px' }, pill('grey', 'PRIVATE WORKSPACE'), ' Kept private to your deployment branch (not contributed upstream).')
              : null,
            h('strong', { style: 'display:block;margin-bottom:6px;font-size:13px' }, `Git Diff (${(res.diff || '').split('\n').filter(Boolean).length} lines)`),
            h('pre', { style: 'max-height:320px;white-space:pre-wrap;margin-bottom:14px' }, res.diff || '(No uncommitted diff in worktree yet)'),
            h('strong', { style: 'display:block;margin-bottom:6px;font-size:13px' }, 'Agent Reasoning Log (tail)'),
            h('pre', { style: 'max-height:240px;white-space:pre-wrap' }, res.log_tail || '(Log empty or still streaming)')));
      } catch (e) {
        cycleInspector.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };

    const contributeCycle = async (cycleId: string) => {
      cycleInspector.replaceChildren(h('div', { class: 'callout' }, `Applying & Tier-0 gating ${cycleId} for contribution to main (Kernel Factory)…`));
      try {
        const res = await fetchJson('/api/app/forge/contribute', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ cycle_id: cycleId, contributor: 'workspace_beta' }),
        });
        if (res.contributed) {
          cycleInspector.replaceChildren(
            h('div', { class: 'callout' },
              pill('green', 'CONTRIBUTED TO MAIN'),
              ' ',
              h('strong', null, `${cycleId} passed Tier-0 and is now live in the shared Kernel Factory & KB!`)));
          void render();
        } else {
          cycleInspector.replaceChildren(
            h('div', { class: 'callout red' },
              pill('red', res.auto_reverted ? 'AUTO-REVERTED' : 'NOT APPLIED'),
              ' ',
              String(res.reason || 'Contribution check failed')));
        }
      } catch (e) {
        cycleInspector.replaceChildren(h('div', { class: 'callout red' }, String(e)));
      }
    };

    // Interactive Rule Engine KB Regression-Replay Tester
    const ruleTestOut = h('div', { style: 'margin-top:12px' });
    const testRule = async (ruleId: string, newValue: unknown, label: string) => {
      ruleTestOut.replaceChildren(h('p', { class: 'sub' }, `Replaying KB against ${label}…`));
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
                ? `Checked ${gate.kb_records_replayed ?? 0} verified KB records in <1s — zero regressions detected.`
                : conflicts.map((c) => `[${c.kb_id || c.id}] ${c.reason || c.claim}`).join(' · '))));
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

    // Header Hero + Live HF Model Bar
    const hero = h('div', { class: 'hero-panel reveal', style: 'margin-bottom:10px' },
      h('div', { style: 'display:flex;justify-content:space-between;align-items:flex-start;gap:20px;flex-wrap:wrap' },
        h('div', null,
          h('div', { class: 'eyebrow' }, 'Arc · Neon Autonomous Inference Autoresearcher'),
          h('h1', null, `${model.split('/').pop()} on ${gpus}× ${hw}`),
          h('p', { class: 'lede' },
            'Paste any HuggingFace model to compute its Speed-of-Light floor, parallelism layout, and M1 → M10 roadmap — then let Arc discover, Oracle-verify, and contribute winning kernels to the Kernel Factory.')),
        h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' },
          ov.live_run?.run_id ? h('a', { class: 'btn blue', href: `/runs/${encodeURIComponent(ov.live_run.run_id)}` }, `Open Live Run (Round ${ov.live_run.round ?? 'Live'}) →`) : null,
          h('a', { class: 'btn primary', href: '/launch' }, '+ Launch Model'),
          h('a', { class: 'btn', href: '/deepseek-comparison.html', target: '_blank', rel: 'noopener' }, 'Neon vs Opus ↗'),
          h('button', {
            class: `btn ${autoRefresh ? 'blue' : ''}`,
            onclick: () => {
              autoRefresh = !autoRefresh;
              if (timer != null) { window.clearInterval(timer); timer = null; }
              if (autoRefresh) timer = window.setInterval(() => void render(), 10_000);
              void render();
            },
          }, autoRefresh ? 'Auto 10s: ON' : 'Auto 10s: OFF'),
          h('button', { class: 'btn', onclick: () => void render() }, 'Refresh'))),
      h('div', { class: 'card soft', style: 'margin-top:16px;display:flex;flex-direction:column;gap:10px' },
        h('div', { style: 'display:flex;gap:10px;align-items:center;flex-wrap:wrap' },
          modelSelect, hwSelect, gpuSelect, fabricSelect,
          h('div', { style: 'flex:1;min-width:260px;display:flex;gap:8px;align-items:center' },
            hfInput,
            h('button', { class: 'btn sm blue', onclick: () => void registerHf() }, 'Analyze HF Model'))),
        hfMsgEl),
      h('div', { class: 'kv kv-6' },
        h('div', null, h('b', null, fmtMs(solB1.total_sol_ms)), h('span', null, `${hw} b=1 SoL Floor`)),
        h('div', null, h('b', null, fmtMs(solB16.total_sol_ms)), h('span', null, `${hw} b=16 SoL Floor`)),
        h('div', null, h('b', null, String(par.recommended?.label || '—')), h('span', null, 'v0.5 Parallelism Winner')),
        h('div', null, h('b', null, `${forge.total_recoverable_ms_b16 ?? 0} ms`), h('span', null, 'b=16 Gap to SoL')),
        h('div', null, h('b', null, `${factory.length} kernels`), h('span', null, 'Kernel Factory Catalog')),
        h('div', null, h('b', null, `${oracleHistory.length} / ${rules.length}`), h('span', null, 'Oracle Runs / KB Rules'))));

    // Clean Tab Bar
    const tabDef: [ForgeTab, string][] = [
      ['overview', 'Overview & SoL'],
      ['milestones', `M1 → M10 & CUPTI (${proposals.length || (forge.anomalies || []).length})`],
      ['factory', `Oracle & Kernel Factory (${cycles.length} cycles)`],
      ['rules', `Formal Proofs & Rules (${rules.length})`],
    ];
    const tabBar = h('div', { class: 'tabs', style: 'margin-top:20px' },
      ...tabDef.map(([id, label]) =>
        h('button', {
          type: 'button',
          class: `tab-btn ${activeTab === id ? 'on' : ''}`,
          onclick: () => { activeTab = id; void render(); },
        }, label)));

    // Tab 1: Overview & SoL
    const secStages = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v0 → v4'), 'Version Principles Lifecycle'),
      h('div', { class: 'grid3', style: 'margin-top:14px' },
        ...stages.map((st) => {
          const tone = st.state === 'done' ? 'green' : st.state === 'active' ? 'blue' : 'amber';
          return h('div', { class: 'card' },
            h('div', { style: 'display:flex;justify-content:space-between;align-items:center;margin-bottom:8px' },
              h('strong', { style: 'font-size:15px' }, `${st.version} · ${st.title}`),
              pill(tone, String(st.state || 'pending').replace('_', ' '))),
            h('p', { class: 'sub', style: 'margin:0' }, st.summary || ''));
        })));

    const secRoof = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v0.5'), `Hardware-Agnostic Speed-of-Light & Multi-Axis Parallelism (${par.hardware} · ${par.interconnect})`),
      h('div', { class: 'card', style: 'margin-top:14px' },
        h('h3', null, `${hw} Decode b=16 Speed-of-Light Breakdown (${fmtMs(solB16.total_sol_ms)} Physical Floor)`),
        solStack,
        solLegend),
      h('div', { class: 'grid2', style: 'margin-top:18px' },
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

    // Tab 2: M1->M10 & CUPTI Anomalies
    const secForge = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v2 / v3'), 'Dynamically Synthesized M1 → M10 & First-Principles CUPTI Anomalies'),
      h('p', { class: 'sub' }, 'Arc synthesizes a model- and hardware-specific M1 → M10 roadmap and surfaces CUPTI physics anomalies (overlap spin-wait, batch dispatch cliffs, super-linear bottlenecks, collective skew) automatically without hardcoded flags.'),
      h('div', { class: 'grid2', style: 'margin-top:16px' },
        h('div', { class: 'card' },
          h('h3', null, `10 Progressive Milestones (M1 → M10 · ${forge.milestones_done ?? 0}/${forge.milestones_total ?? 10} Done)`),
          h('p', { class: 'muted', style: 'font-size:12px;margin:0 0 8px' }, `Synthesized for ${model.split('/').pop()} on ${gpus}× ${hw} (${par.recommended?.label || interconnect})`),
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
            h('h3', { style: 'margin:0' }, `CUPTI Anomaly Proposals (${proposals.length})`),
            h('div', { class: 'ctl' },
              backendSelect,
              proposals.length > 0
                ? h('button', { class: 'btn sm primary', onclick: () => void launchLoop() }, 'Run Autonomous Loop')
                : null)),
          loops.length > 0
            ? h('div', { class: 'callout', style: 'margin-bottom:10px;padding:10px 12px;font-size:12.5px' },
                pill(loops[0].status === 'running' ? 'blue' : 'green', String(loops[0].status || 'done').toUpperCase()),
                ' ',
                h('strong', null, `Latest outer loop: ${loops[0].loop_id}`),
                ` · setting: ${loops[0].active_setting || activeSetting} · rounds: ${(loops[0].rounds || []).length} · stop: ${loops[0].stop_reason || 'running'}`)
            : null,
          proposals.length === 0
            ? h('p', { class: 'sub' }, `No CUPTI profile recorded yet for ${model.split('/').pop()} — click Launch Model to run v0 → v1 profiling and let Arc discover anomalies automatically.`)
            : h('table', null,
                h('thead', null, h('tr', null, h('th', null, 'Anomaly Target'), h('th', { class: 'n' }, 'Est Save'), h('th', { class: 'n' }, 'Action'))),
                h('tbody', null,
                  ...proposals.map((p) =>
                    h('tr', null,
                      h('td', null,
                        pill('blue', p.milestone),
                        ' ',
                        p.anomaly_kind ? pill('grey', String(p.anomaly_kind).replace(/_/g, ' ')) : null,
                        ' ',
                        h('strong', null, p.title),
                        h('div', { class: 'muted', style: 'font-size:12px;margin-top:3px' }, p.mechanism || ''),
                        (p.falsified_dead_ends || []).length
                          ? h('div', { class: 'muted', style: 'font-size:11px;margin-top:3px' }, `Oracle memory: ${(p.falsified_dead_ends || []).length} dead-end(s) excluded · ${(p.confirmed_oracle_wins || []).length} proven win(s)`)
                          : null),
                      h('td', { class: 'n pos' }, `-${Number(p.est_save_ms || 0).toFixed(2)} ms`),
                      h('td', { class: 'n', style: 'white-space:nowrap' },
                        h('button', { class: 'btn sm', style: 'margin-right:6px', onclick: () => void loadBrief(p.proposal_id) }, 'Brief'),
                        h('button', { class: 'btn sm blue', onclick: () => void launchCycle(p.proposal_id) }, 'Run Agent')))))))),
      briefBox);

    // Tab 3: Oracle Verdicts + Live Autonomous Cycles + Contribute to Kernel Factory
    const secCycles = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Autonomous'), 'Live Coding-Agent Cycles & Contribute to Kernel Factory (`main`)'),
      h('p', { class: 'sub' }, 'When Arc discovers a verified speedup for your deployment, inspect its exact diff & Oracle result — then choose whether to contribute it to `main` (strengthening the shared Kernel Factory) or keep it private.'),
      cycles.length === 0
        ? h('div', { class: 'callout', style: 'margin-top:14px' }, 'No autonomous agent cycles recorded yet — run one from M1 → M10 & CUPTI.')
        : h('div', { class: 'card', style: 'margin-top:14px' },
            h('table', null,
              h('thead', null,
                h('tr', null,
                  h('th', null, 'Cycle ID'),
                  h('th', null, 'Target / Milestone'),
                  h('th', null, 'Agent'),
                  h('th', { class: 'n' }, 'Diff'),
                  h('th', { class: 'n' }, 'Status'),
                  h('th', { class: 'n' }, 'Actions'))),
              h('tbody', null,
                ...cycles.map((cy: Any) => {
                  const atts: Any[] = cy.attempts || [];
                  const diffLines = atts.reduce((acc, a) => Math.max(acc, Number(a.diff_lines || 0)), 0);
                  const tone = cy.promoted || cy.status === 'promoted' || cy.status === 'oracle_passed' || cy.status === 'tier0_passed' ? 'green' : cy.status === 'running' ? 'blue' : cy.status === 'dry_run_ready' ? 'grey' : 'red';
                  const canContrib = diffLines > 0 && !cy.promoted && (cy.tier0_passed || cy.status === 'oracle_passed' || cy.status === 'tier0_passed');
                  return h('tr', null,
                    h('td', null, h('code', null, cy.cycle_id), cy.branch ? h('div', { class: 'muted', style: 'font-size:11.5px' }, cy.branch) : null),
                    h('td', null, pill('blue', cy.milestone || 'Forge'), ' ', h('strong', null, cy.proposal_id)),
                    h('td', null, h('code', null, cy.backend || 'auto')),
                    h('td', { class: 'n' }, cy.dry_run ? 'dry-run' : `${diffLines} lines`),
                    h('td', { class: 'n' }, pill(tone, String(cy.status || 'unknown').replace(/_/g, ' '))),
                    h('td', { class: 'n', style: 'white-space:nowrap' },
                      h('button', { class: 'btn sm', style: 'margin-right:6px', onclick: () => void inspectCycle(cy.cycle_id) }, 'Diff'),
                      canContrib
                        ? h('button', { class: 'btn sm primary', onclick: () => void contributeCycle(cy.cycle_id) }, 'Contribute → main')
                        : null));
                })))),
      cycleInspector);

    const secFactory = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Kernel Factory'), `Shared Verified Kernel Catalog (${factory.length} in main)`),
      h('p', { class: 'sub' }, 'Every kernel contributed to `main` becomes immediately discoverable by future autonomous runs across new models and hardware backends.'),
      h('div', { class: 'card', style: 'margin-top:14px' },
        h('table', null,
          h('thead', null, h('tr', null, h('th', null, 'Milestone'), h('th', null, 'Kernel Primitive'), h('th', null, 'HW'), h('th', { class: 'n' }, 'Source'))),
          h('tbody', null,
            ...factory.map((k: Any) =>
              h('tr', null,
                h('td', null, pill('blue', k.milestone || 'KF')),
                h('td', null, h('strong', null, k.id), h('div', { class: 'muted', style: 'font-size:12px;margin-top:2px' }, k.summary || '')),
                h('td', null, h('code', null, k.hw || 'H200')),
                h('td', { class: 'n' }, pill(k.status === 'contributed_to_main' ? 'green' : 'grey', k.source || 'built-in'))))))));

    const secOracle = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Tier 1'), 'Independent CUDA-Graph Mid-State Test Oracle Verdicts'),
      h('p', { class: 'sub' }, 'Every candidate kernel is measured inside pure CUDA graph replay (`_bench_graph_us`) for accuracy, bit-determinism (`graph_eq`), latency speedup, and HBM MBU% in ~60s before touching multi-GPU full-model profiles.'),
      oracleHistory.length === 0
        ? h('div', { class: 'callout', style: 'margin-top:14px' }, 'No Tier-1 Mid-State Oracle verdicts recorded yet.')
        : h('div', { style: 'display:flex;flex-direction:column;gap:16px;margin-top:14px' },
            ...oracleHistory.slice(0, 4).map((v) =>
              h('div', { class: 'card' },
                h('div', { style: 'display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px' },
                  h('div', null,
                    h('strong', { style: 'font-size:16px' }, v.candidate_id),
                    ' ',
                    pill(v.passed ? 'green' : 'amber', v.passed ? 'ORACLE PASS' : String(v.decision || 'MIXED SWEEP').toUpperCase())),
                  h('div', { class: 'muted', style: 'font-size:13px' },
                    `Geomean ${Number(v.geomean_speedup || 0).toFixed(2)}× · Mean MBU ${fmtPct(v.mean_mbu_pct)} · ${(v.checks || []).length} checks`)),
                h('div', { style: 'max-height:340px;overflow:auto' },
                  h('table', null,
                    h('thead', null,
                      h('tr', null,
                        h('th', null, 'Check'),
                        h('th', { class: 'n' }, 'Base µs'),
                        h('th', { class: 'n' }, 'Cand µs'),
                        h('th', { class: 'n' }, 'Speedup'),
                        h('th', { class: 'n' }, 'Max Diff'),
                        h('th', { class: 'n' }, 'Graph Eq'))),
                    h('tbody', null,
                      ...(v.checks || []).map((c: Any) =>
                        h('tr', null,
                          h('td', null, h('code', null, c.name), c.notes ? h('div', { class: 'muted', style: 'font-size:11.5px' }, c.notes) : null),
                          h('td', { class: 'n' }, Number(c.baseline_us || 0).toFixed(1)),
                          h('td', { class: 'n' }, Number(c.candidate_us || 0).toFixed(1)),
                          h('td', { class: 'n ' + (Number(c.speedup || 0) >= 1.03 ? 'pos' : '') }, `${Number(c.speedup || 0).toFixed(2)}×`),
                          h('td', { class: 'n' }, c.bit_exact ? pill('green', '0 ULP') : Number(c.max_abs_diff || 0).toExponential(1)),
                          h('td', { class: 'n' }, pill(c.graph_eq && c.replay_self_eq ? 'green' : 'red', c.graph_eq && c.replay_self_eq ? 'Exact' : 'Fail')))))))))));

    // Tab 4: Formal Proofs, Verification Ladder, Cache Governor & Playbooks
    const fv: Any = ov.formal_verification || null;
    const secLadderPlaybooks = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'Tractability & Safety'), '5-Tier Verification Ladder (incl. Tier 0.5 Z3/Lean Formal Gate) & Playbooks'),
      fv ? h('div', { class: 'callout', style: 'margin-top:14px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap' },
        h('div', null,
          pill(fv.passed ? 'green' : 'red', `Tier 0.5 ${fv.verdict}`),
          ' ',
          h('strong', null, `${fv.solver} · ${fv.summary?.smt_theorems_proven}/${fv.summary?.smt_theorems_total} UNSAT · ${fv.summary?.runtime_checks_proven}/${fv.summary?.runtime_checks_total} 0-ULP GDN/KV · ${fv.summary?.canaries_caught}/${fv.summary?.canaries_total} Corruption Canaries Caught`),
          h('div', { class: 'muted', style: 'font-size:12px;margin-top:4px' }, `Lean 4 spec: ${fv.lean_spec?.path} (${fv.lean_spec?.theorems} theorems, sha ${fv.lean_spec?.sha256}) · cert ${fv.certificate_sha256}`)),
        h('a', { class: 'btn sm blue', href: '/deployments' }, 'Open Cache Governor & Proofs →')) : null,
      h('div', { class: 'grid2', style: 'margin-top:16px' },
        h('div', { class: 'card' },
          h('h3', null, '5-Tier Verification Ladder (Formal Safety + Zero Wasted GPUs)'),
          h('table', null,
            h('thead', null, h('tr', null, h('th', null, 'Tier'), h('th', null, 'Budget'), h('th', null, 'Purpose & Gate'))),
            h('tbody', null,
              ...(ladder.tiers || []).map((t: Any) =>
                h('tr', null,
                  h('td', null, pill(t.tier === 0.5 ? 'green' : t.tier === 3 ? 'amber' : 'blue', `Tier ${t.tier}`)),
                  h('td', null, `${t.max_wall_s}s · ${t.gpus} GPU`),
                  h('td', null, h('strong', null, t.name), h('div', { class: 'muted', style: 'font-size:12px' }, t.pass_criteria))))))),
        h('div', { class: 'card' },
          h('h3', null, `Reusable Optimization Playbooks (${playbooks.length})`),
          h('div', { style: 'max-height:360px;overflow:auto;display:flex;flex-direction:column;gap:10px' },
            ...playbooks.map((pb) =>
              h('div', { style: 'border-top:1px solid var(--line);padding-top:8px' },
                h('div', null, pill('grey', pb.stage), ' ', h('strong', null, pb.pattern)),
                h('div', { class: 'muted', style: 'font-size:12px;margin-top:3px' }, `Proven: ${pb.proven_result}`)))))));

    const secRules = h('section', null,
      h('h2', null, h('span', { class: 'stage' }, 'v4'), 'Self-Updating Rule Engine & Targeted KB Regression-Replay Gate'),
      h('p', { class: 'sub' }, 'Arc automatically reconciles its engineering rules when Tier-1 CUDA-Graph Oracles falsify older assumptions — gating every rule change in <1s against all hash-chained KB entries.'),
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
                h('td', null, h('code', { style: 'word-break:break-word;white-space:normal;display:inline-block;max-width:320px' }, typeof r.value === 'object' ? JSON.stringify(r.value) : String(r.value))),
                h('td', null, r.description || ''),
                h('td', { class: 'n' }, pill('green', `v${r.version}`))))))),
      auditLog.length > 0
        ? h('p', { class: 'details' }, `Rule audit log: ${auditLog.length} recorded self-update transition(s).`)
        : null);

    if (!alive) return;
    const tabBody: Child[] =
      activeTab === 'overview' ? [secStages, secRoof]
        : activeTab === 'milestones' ? [secForge]
          : activeTab === 'factory' ? [secCycles, secFactory, secOracle]
            : [secLadderPlaybooks, secRules];

    root.replaceChildren(
      h('div', { class: 'v2' },
        h('div', { class: 'screen' },
          h('div', { class: 'wrap' }, hero, tabBar, ...tabBody))));
  };

  void render();
  return () => {
    alive = false;
    if (timer != null) window.clearInterval(timer);
  };
}
