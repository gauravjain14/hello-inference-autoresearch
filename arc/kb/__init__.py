"""The knowledge base: findings tied to their evidence, per model family, hardware and workload.

A finding is a prior, not a rule. The planner and the orchestrator read it (to plan, and to weight levers when ranking
them), every real run writes what it measured, and a newer finding overturns an older one: explicitly by naming it in
`supersedes`, and for lever results by being the most recent measurement in the same scope. Nothing is ever edited or
removed.

Where findings live:
  arc/kb/seed.jsonl            reviewed findings, in git (seeded from docs/lessons.md #20, docs/time_accounting.md,
                               runs/dsv41-h200/levers.json and its ledger)
  <canonical>/state/kb.jsonl  findings runs add, hash-chained like the ledger (arc.ledger): ONE store for every
                               checkout, in the canonical home (arc/canonical.py: $ARC_CANONICAL, else the main worktree
                               of `git worktree list`), whatever ARC_HOME a checkout runs with. Records older
                               per-checkout stores still hold: `python -m arc.kb stranded`, then `adopt` (stranded.py)

Provenance: only our own measurements and public sources. An evidence path must resolve inside this repository and
avoid the deny list; a URL must be https on an allowed public host (arc/kb/settings.py, an operator setting).

    from arc import kb
    kb.query(family="deepseek_v41", hardware="H200")
    kb.seed_add(kb.Finding(...))   # a reviewed finding into the seed (git): validated, every link verified
    kb.lever_prior("Cap max_batch_tokens at 4,096-8,192 under attention DP (stand-in for vLLM's "
                   "long-prefill-token-threshold)", family="deepseek_v41", hardware="H200", workload="agentx")
"""
from __future__ import annotations

from arc.kb.evidence import provenance, verify, verify_link  # noqa: F401
from arc.kb.priors import applicable, capabilities, lever_prior, relevant  # noqa: F401
from arc.kb.settings import settings  # noqa: F401
from arc.kb.store import (CONFIDENCE, FEATURE_TAGS, KINDS, SEED, Finding, add, chain, lever_id, load,  # noqa: F401
                          query, recover, seed_add, store_path, validate)
