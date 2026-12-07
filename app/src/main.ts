import { phoneTables } from './phone-tables';
import './styles/tokens.css';
import './styles/base.css';
import './styles/components.css';
import './styles/charts.css';
import './styles/pages.css';
import './styles/print.css';
import './styles/next.css';
import './styles/frontier.css';

import { PRODUCT } from './config';
import { h } from './dom';
import { icon } from './icons';
import { nextRunPage } from './pages/next-run';
import { nextStagePage } from './pages/next-stage';
import { route, start } from './router';
import { button, link, emptyState } from './ui';
import { runsPage } from './pages/runs';
import { newRunPage } from './pages/new-run';
import { runPage } from './pages/run';
import { reportPage } from './pages/report';
import { resultsPage } from './pages/results';
import { modelPage, modelsHome } from './pages/model-page';
import { runPage as runLivePage } from './pages/run-page';
import { deploymentsPage } from './pages/deployments-page';
import { insightsPage } from './pages/insights-page';
import { launchPage } from './pages/launch-page';
import { alertsPage } from './pages/alerts-page';
import { comparePage } from './pages/compare-page';
import { operationsPage } from './pages/operations-page';
import { researchPage } from './pages/research-page';
import { homePage } from './pages/home-page';
import { deploymentV2, deploymentsV2, homeV2, researchV2, roadmapV2, rooflineV2, settingsV2, runV2 } from './v2/screens';
import { forgeV2 } from './v2/forge-page';
import { targetsV2 } from './v2/targets-page';
import { modelsV2 } from './v2/models-page';
import { installCommandPalette, openCommandPalette } from './v2/command-palette';
import './v2/v2.css';
import { flagsReady } from './flags';

const navHome = link('/home', 'Home');
const navTargets = link('/targets', 'Targets');
const navModels = link('/models', 'Models');
const navForge = link('/forge', 'Forge');
const navRuns = link('/runs', 'Runs');
const navDeployments = link('/deployments', 'Deploy');
const navRoadmap = link('/roadmap', 'Roadmap');
const navInsights = link('/insights', 'Insights');
const navSettings = link('/settings', 'Settings');
const navAlerts = link('/alerts', 'Alerts');
const cmdkBtn = h('button', {
  type: 'button',
  class: 'cmdk-trigger',
  title: 'Command palette (⌘K)',
  'aria-label': 'Open command palette',
  onclick: () => openCommandPalette(),
}, h('span', null, 'Jump'), h('kbd', null, '⌘K'));
const header = h('header', { class: 'shell-header' },
  h('div', { class: 'shell-header-inner' },
    (() => {
      const b = link('/home', h('span', { class: 'wordmark' }, PRODUCT.name, h('i', { 'aria-hidden': 'true' })));
      b.className = 'brand';
      b.setAttribute('aria-label', `${PRODUCT.name}, home`);
      return b;
    })(),
    h('nav', { class: 'nav', 'aria-label': 'Main' }, navHome, navTargets, navModels, navForge, navRuns, navDeployments, navRoadmap),
    h('div', { class: 'header-actions' },
      cmdkBtn,
      themeToggle(),
      button({ label: 'Launch model', icon: 'plus', variant: 'primary', href: '/launch', attrs: { 'data-act': 'new-run' } }))));

/** Light is the default; dark is a choice kept per browser. */
function themeToggle(): HTMLElement {
  const isDark = () => document.documentElement.dataset.theme === 'dark';
  const b = button({ icon: isDark() ? 'sun' : 'moon', variant: 'ghost', ariaLabel: 'Switch between light and dark', attrs: { 'data-act': 'theme' },
    onClick: () => {
      const dark = !isDark();
      if (dark) document.documentElement.dataset.theme = 'dark';
      else delete document.documentElement.dataset.theme;
      try { localStorage.setItem('arc.theme', dark ? 'dark' : 'light'); } catch { /* private mode: the choice lasts this page */ }
      b.replaceChildren(icon(dark ? 'sun' : 'moon'));
      b.title = dark ? 'Light theme' : 'Dark theme';
    } });
  b.title = isDark() ? 'Light theme' : 'Dark theme';
  return b;
}

// print on paper colours: a dark page prints in the light theme
let printDark = false;
window.addEventListener('beforeprint', () => { printDark = document.documentElement.dataset.theme === 'dark'; if (printDark) delete document.documentElement.dataset.theme; });
window.addEventListener('afterprint', () => { if (printDark) document.documentElement.dataset.theme = 'dark'; });

const main = h('main', { id: 'main' });
document.getElementById('app')!.append(header, main);

route('/next/runs', 'runs', runsPage);  // the run list: the same page as /runs
route('/next/runs/:id/:stage', 'next', nextStagePage);  // a stage's own page (v0.5 first)
route('/next/runs/:id', 'next', nextRunPage);  // the stage-based run page: a mockup until the lead approves it
route('/home', 'home', homeV2);   // Screen 1 (the approved v2); the earlier Home stays at /home/v1
route('/targets', 'v2tgt', targetsV2); // Per-(model, hw×count, regime) Compiled Targets Explorer
route('/forge', 'forge', forgeV2); // Arc Neon Autonomous ForgeMegakernel, v0->v4 Roofline, Rules & Oracle
route('/home/v1', 'home', homePage);
route('/deployments', 'v2dep', deploymentsV2);
route('/roadmap', 'v2road', roadmapV2);
route('/settings', 'v2set', settingsV2);   // your workspace: needs you, your models, running now (the landing page)
route('/models', 'models', modelsV2);
route('/models/v1', 'models', modelsHome);
route('/insights', 'insights', insightsPage);   // live traffic on the launch endpoint, and GPU capacity
route('/launch', 'launch', launchPage);   // Launch a model: the guided form (the older form at /runs/new stays)
route('/alerts', 'alerts', alertsPage);   // what fires, the rules, where alerts go
route('/operations', 'operations', operationsPage);   // what costs GPUs or blocks work now (Settings, out of the way)
route('/run/:id', 'live', runV2);   // Screen 4 (the approved v2): state, controls, timeline, Add a measurement
route('/run/:id/v1', 'live', runLivePage);   // the run's stages, agents and communication (docs/design_direction.md)
route('/models/:slug/roofline', 'models', rooflineV2);   // Screen 2b
route('/models/:slug/deployment', 'v2dep', deploymentV2);   // Screen 5
route('/models/:slug/deployments', 'models', deploymentsPage);   // versions, swap, rollback, keys, usage, price
route('/models/:slug/compare', 'models', comparePage);   // two settings side by side
route('/models/:slug', 'models', researchV2);   // Screens 2 and 3: the research by stages
route('/models/:slug/research/v1', 'models', researchPage);   // a model's research view: the autoresearcher's own page
route('/models/:slug/results', 'models', modelPage);   // the earlier results page, kept while the research view grows
route('/runs', 'runs', runsPage);
route('/runs/new', 'new', newRunPage);
route('/runs/:id/report', 'report', reportPage);
route('/results/:id', 'results', resultsPage);
route('/runs/:id/:tab', 'run', runPage);
route('/runs/:id', 'run', runPage);
route('/404', 'notfound', (el) => {
  el.append(h('div', { class: 'page' }, emptyState({ icon: 'search', title: 'Page not found', body: 'This address does not match any page.',
    actions: button({ label: 'All runs', href: '/runs', variant: 'secondary' }) })));
});

document.title = PRODUCT.name;
phoneTables(main);   // the older pages' tables as blocks on a phone
installCommandPalette();
await flagsReady;  // before the first page: controls must not show for a moment and then switch off
start(main, (name) => {
  document.title = name === 'new' ? `New run · ${PRODUCT.name}` : PRODUCT.name;
  navHome.setAttribute('aria-current', name === 'home' ? 'page' : 'false');
  navTargets.setAttribute('aria-current', name === 'v2tgt' ? 'page' : 'false');
  navForge.setAttribute('aria-current', name === 'forge' ? 'page' : 'false');
  navRuns.setAttribute('aria-current', name === 'runs' || name === 'run' || name === 'live' ? 'page' : 'false');
  navModels.setAttribute('aria-current', name === 'models' ? 'page' : 'false');
  navInsights.setAttribute('aria-current', name === 'insights' ? 'page' : 'false');
  navDeployments.setAttribute('aria-current', name === 'v2dep' ? 'page' : 'false');
  navRoadmap.setAttribute('aria-current', name === 'v2road' ? 'page' : 'false');
  navSettings.setAttribute('aria-current', ['v2set', 'insights', 'alerts', 'operations'].includes(name) ? 'page' : 'false');
  navAlerts.setAttribute('aria-current', name === 'alerts' ? 'page' : 'false');
  document.body.dataset.route = name;
});
