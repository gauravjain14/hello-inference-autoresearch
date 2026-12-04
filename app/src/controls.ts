// Which steering controls are on, and what each one really changes. A control is on only when the tests that show what it
// changes are in the code this app was built from (vite.config.ts lists the test names in arc/tests/test_steering*.py,
// leaving out any test marked skip or xfail). This shows that the tests exist, not that they passed.
// If such a test is missing or renamed, its control turns off by itself. Stop is not governed here: it always works.
import { isActive } from './model';

declare const __STEER_TESTS__: string[];
export type Control = 'loads' | 'speed' | 'deployment' | 'redirect';
type RunLike = { status?: string; phases?: { name: string; state: string }[] };

/** The tests that show what a control changes (lane S). */
const PROOF: Record<Control, string[]> = {
  loads: ['test_the_owner_steers_a_running_run'],                       // every measurement at the new loads
  speed: ['test_the_targets_change_the_plan', 'test_the_targets_change_a_job_only_through_the_saved_layout',
    'test_no_code_that_runs_a_job_reads_the_targets'],
  redirect: ['test_a_redirects_text_is_in_every_later_agents_brief', 'test_a_redirect_reaches_every_working_agent_at_its_next_lane_tool_call',
    'test_a_redirects_re_plan_waits_for_the_loop', 'test_a_redirect_after_the_run_finished_changes_nothing_even_when_it_is_started_again'],
  deployment: ['(none)'],                                               // the engine runs the saved layout, but the app does not change it yet
};
const proven = (c: Control) => PROOF[c].every((t) => __STEER_TESTS__.includes(t));
const started = (run: RunLike, phase: string) => (run.phases ?? []).some((p) => p.name === phase && p.state !== 'pending');

/** off: why the control is read only (one short line), or null. note: what it changes and when, while it is on. */
export function control(c: Control, run: RunLike): { off: string | null; note: string | null } {
  const no = (off: string) => ({ off, note: null });
  if (c === 'deployment') return no('Read only here. The engine runs the layout saved when its phase starts.');
  if (!proven(c)) return no('Read only: the test that shows what this changes is not in this version.');
  if (run.status !== undefined && !isActive(run.status)) return no('Read only: the run is not running.');
  if (c === 'loads') return started(run, 'calibration') ? no('Locked: measuring has started.') : { off: null, note: null };
  if (c === 'speed') {
    return started(run, 'engine') ? no('Read only: the engine phase has started, so this would change only a suggestion.')
      : { off: null, note: 'Changes the plan, and so the layout saved when the engine phase starts, which the engine runs. Agents aren’t told.' };
  }
  if (started(run, 'report')) return no('Off: no agent is left to receive it.');
  // agents already working get the text at their next step, in every phase that can have agents
  return { off: null, note: 'Working agents get your text at their next step, and later agents when they start; the re-plan happens in the loop. Reviewers never get it.' };
}
export const controlOff = (c: Control, run: RunLike): string | null => control(c, run).off;
