// What our records say about this model on this GPU, on run pages and in New run: a failed check, a pair we have never
// tested, or nothing to add (see tested.ts).
import type { RunDetail } from '../api';
import { h } from '../dom';
import { countVerdicts, modelName } from '../model';
import { dateTime } from '../format';
import { pairInfo, resinRun } from '../tested';
import { banner, link } from '../ui';
import { allRuns, api } from '../api';
import { engineWords, qualityOf } from '../quality';

/** Dry runs are simulated and say so already; the notice is about real engines. */
export const erratumNotice = (run: RunDetail): HTMLElement | null => (run.dry_run ? null : pairNotice(run.model, run.hardware?.gpu));  // a run page shows its own verdicts, so nothing is added for a tested pair

export function pairNotice(model: string | null | undefined, gpu: string | null | undefined, showTested = false): HTMLElement | null {
  if (!model || !gpu) return null;
  const host = h('div', { class: 'collapse-empty' });
  pairInfo(model, gpu).then(({ state: t, verdict: v, all }) => {
    // a check of the whole engine that failed is said on every page
    if (t === 'tested' && typeof v === 'object' && !v.oneChange && v.bad) {
      // the old check, until a newer engine's status is known; then the current release leads and the old check is history
      const old = (label: string, tone: 'warn' | 'accent') => banner(tone, tone === 'warn' ? 'alert' : 'clock',
        h('strong', null, `${label}${v.engine ? `Engine ${v.engine}` : 'An engine of ours'} failed its check with ${modelName(model)} on ${gpu}${v.t ? ` on ${dateTime(v.t)}` : ''}. `),
        v.rule ? `The rule of that check: ${v.rule}. ` : '', h('span', { class: 'subtle' }, `${countVerdicts(all.map((x) => x.word))}. Record: ${v.source}.`));
      host.replaceChildren(old('', 'warn'));
      allRuns().then(({ runs }) => runs.find((r) => r.source === 'app_api' && r.model === model && (r.extras as any)?.release)).then((r) => (r ? api.appRun(r.id) : null)).then((d) => {
        const x = (d?.extras ?? {}) as any, rel = x.release as { commit?: string; setting?: string; reason?: string } | undefined;
        const groups = (x.quality_by_setting ?? []) as { title: string; value: string; note: string; setting: string | null; config: string[];
          sessions?: { ours?: { t?: number } }[] }[];
        if (!d || !rel?.commit || rel.commit === v.engine) return;
        // the release's own gate first (its setting, on its own serving config), then every other setting measured, each by its config
        const mine = groups.find((g) => g.setting === rel.setting && g.config.some((c) => /own serving config/.test(c)));
        const others = groups.filter((g) => g !== mine && g.setting && !String(g.setting).startsWith('engine ') && !String(g.setting).startsWith('no engine'));
        const earlier = groups.filter((g) => String(g.setting ?? '').startsWith('engine '));
        const gist = (g: { note: string }) => g.note.split('. The rule')[0];
        const when = mine ? Math.max(...(mine.sessions ?? []).map((s) => s.ours?.t ?? 0)) : 0;
        const allPass = mine ? /^(\d+) of \1 pass$/.test(mine.value) : false;   // "3 of 3 pass, 2 without a verdict" is not all
        const now = h('div', { class: 'release-now' });
        if (mine) now.replaceChildren(banner(allPass ? 'good' : 'warn', allPass ? 'check' : 'alert',
          h('strong', null, `Current release: engine ${rel.commit}, setting ${rel.setting}. Quality gate on its own serving config: ${mine.value}${when ? `, ${dateTime(when)}` : ''}. `),
          `${gist(mine)}. `,
          others.length ? h('div', { class: 't-13', style: 'margin-top:4px' }, 'Other settings measured: ', others.map((g) => `${g.title.replace(/^Quality, setting /, '')}: ${g.value}`).join('; '), '.') : '',
          earlier.length ? h('div', { class: 't-13 subtle', style: 'margin-top:4px' }, 'Earlier, at the bench harness\u2019s own config (not a named setting): ', earlier.map((g) => `${g.title.replace(/^Quality, /, '').replace(/, bench harness config \(not a named setting\)$/, '')} ${g.value}`).join('; '), '.') : '',
          link(`/runs/${encodeURIComponent(d.id)}/correctness`, 'All scores')));
        else {
          const q = qualityOf(d), words = q ? engineWords(q, rel.commit) : [], bad = words.filter((w) => w.endsWith('fail')).length;
          now.replaceChildren(banner('warn', 'alert', h('strong', null, `Current release: engine ${rel.commit}. No quality gate on its own serving config is recorded. `),
            words.length ? `By the benchmark rule, at another config: ${bad} failed, ${words.length - bad} passed. ` : '', link(`/runs/${encodeURIComponent(d.id)}/correctness`, 'All scores')));
        }
        host.replaceChildren(now, h('div', { class: 'release-history', style: 'margin-top:8px' }, old('History, an engine not served now: ', 'accent')));
      }).catch((e) => console.warn("the later engine's results could not be shown:", e));
      return;
    }
    if (t === 'tested') {
      if (!showTested && v !== 'unreadable') return;
      const seen = h('strong', null, `We have run our engine with ${modelName(model)} on ${gpu}. `);
      host.replaceChildren(v === 'none' ? banner('accent', 'info', seen, 'No verdict. Running it does not mean it passed.')
        : v === 'unreadable' ? banner('warn', 'alert', seen, 'We could not read its verdicts.')
          : banner(all.some((x) => x.bad || x.now) ? 'warn' : 'accent', all.some((x) => x.bad || x.now) ? 'alert' : 'info', seen, h('div', { class: 'medium' }, `${countVerdicts(all.map((x) => x.word))}.`),
            h('div', { class: 't-13' }, `Newest: ${v.word}${v.now ? ` (${v.now})` : ''}. `, h('span', { class: 'subtle' }, `It judged ${v.oneChange ? 'one change' : 'the engine'}: ${v.what}${v.t ? `, ${dateTime(v.t)}` : ''}.`)),
            all.filter((x) => x.word.startsWith('passed')).flatMap((x) => x.beside.map((t) => h('div', { class: 't-13 warn-text' }, `${x.what}: ${t}`))),
            all.filter((x) => x.now && x !== v).map((x) => h('div', { class: 't-13' }, `${x.what}: superseded. ${x.now!.charAt(0).toUpperCase()}${x.now!.slice(1)}.`))));
      return;
    }
    const resin = resinRun(model, gpu);
    host.replaceChildren(t === 'never'
      ? banner('warn', 'alert', h('strong', null, `We have never tested our engine with ${modelName(model)} on ${gpu}. `), 'Our records show no real run of it there; simulated runs do not count. Treat any plan as a prediction.',
        resin ? h('div', { class: 't-13', style: 'margin-top:4px' }, resin.sameModel ? `Resin\u2019s docs report a run of ${resin.name} on ${resin.gpu}. It is not ours. `
          : `Resin\u2019s docs list ${/^[aeio]/i.test(resin.name) ? 'an' : 'a'} ${resin.name} run on ${resin.gpu}; which ${resin.name} model isn\u2019t stated. It is not ours. `,
        h('a', { href: resin.link, target: '_blank', rel: 'noopener noreferrer' }, 'Resin\u2019s link')) : null)
      : banner('warn', 'alert', h('strong', null, 'We could not check our records. '), `So we cannot say whether we have tested ${modelName(model)} on ${gpu}.`));
  });
  return host;
}
