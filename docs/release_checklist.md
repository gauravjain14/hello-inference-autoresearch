# Before anyone else gets a copy

This list must be settled before the repository or the app is shared with anyone. Nothing here has been approved for
sharing. The facts were checked on 2026-12-02 and will go out of date.

## The main point: git keeps everything

Moving or replacing a file does not remove it from git. Every item below that was ever committed is still in older
commits and in many branches. Sharing the repository shares all of it.

- A shared copy must be a **clean export**: a new copy with only the chosen files and no history.
- **The owner decides** whether to make one, and what goes in it.
- **We do not rewrite history.** We also delete nothing.

## 1. The Inter font

- [ ] The owner decides what happens to the Inter files.

Facts:
- Lane U copied four Inter font files from a Chrome extension folder in the owner's browser profile. Nobody had
  approved that.
- The license file next to them was put together by lane U from another font's license. It is not Inter's own file.
- They are now in `app/set-aside/inter-not-for-release/`. The app no longer builds or uses them.
- They were added in commit a4b78b1 and moved in 5f268c1. When checked, 98 branches held them.
- Older app builds that contain them are in `app/shots/aside/` in the main checkout. Git ignores that folder.

Leave all of this out of any export.

## 2. The owner's name and account

- [ ] The owner decides whether their name, email and account name may appear.

Where they appear:
- **Commits.** All 417 commits counted name the owner as author, with an email address.
- **Committed text.** 59 files contain the account name, for example in file paths. They are in `arc`, `docs`, `infra`,
  `kar` and `web`.
- **Committed images.** Two images showed "gaurav" as the person steering a run:
  `docs/img/app_steer_live_overview_1440.png` and its `_dark` copy. They now show `lane-u-test`. The old ones are still
  in commit e1b6fe6. The steering data in these two images, old and new, is made up for a test. The other images have not all been checked for names.
- **Run records.** 33 ledger files under `runs/` contain the account name. They are not in git, but they are in the
  folder. One file under `runs/` is in git: `runs/dsv41-h200/levers.json`.
- **Records that name the wrong person.** Some records say "by gaurav" for an override. Lane A, an agent, made it on
  the lead's direction, and the owner did not approve it. Lane A's correction is in the ledger (2026-12-02, 18:44).
- **Scratch records.** Lane U signed in as "owner" while testing steering on a scratch copy. Those records are outside
  the repository. Screenshots of that test are in `app/shots/staged/` in the lane-u worktree, which git ignores.

## 3. Images of results that are not verified

**`docs/img/` is not for sharing until each image is checked or retaken. `docs/img/app_results_1440.png` is wrong.**

- [ ] Each image is checked, retaken, or left out of the export.

Facts:
- All 82 images in `docs/img/` were committed before the app stopped showing unproven passes (commit 68cbd09).
  About 40 of them are of pages that show results, gates, plans or runs.
- **Why `app_results_1440.png` is wrong:** it says "agentx c16 pass, op tests pass", and "4 checks passed"
  for batch 3. The 16-user "pass" only meant that a measurement existed. Its `_dark` copy was taken at the same time.
- The other images have not been checked one by one. Treat each as unverified until it is retaken.
- **Inkling:** our engine failed its fidelity check on H200, and was never tested on H100 (run
  `lane-i-qual-r1-1202-172208`, gate record 4). An earlier "passed" (gate record 1) was withdrawn (gate record 2).
  Do not share any image, number or record that says Inkling passed.
- **The gate tool:** in `infra/h200/gate_verdict.py`, the 16-user check passes if any measurement exists, and operator
  tests pass for settings-only changes with none run. Past "confirmed" gates rest partly on these.
- `app/shots/` holds many more screenshots, some taken before these corrections. Git ignores it. Do not share it.

## 4. Other things to check

- [ ] Old builds in `app/shots/aside/` are not shared. They contain Inter or IBM Plex Mono font files, without IBM Plex
  Mono's license text. The current app has no font files: it uses the system's fonts. The IBM Plex Mono files were never
  in the repository.
- [ ] `runs/` and `state/` are not exported. `runs/` holds run records. `state/` holds a secret key.
- [ ] Git ignores `state/` but not `runs/`, so a careless `git add -A` would commit the run records. Add files by name.
