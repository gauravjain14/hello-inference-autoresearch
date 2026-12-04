"""The knowledge base's provenance settings: an operator setting (state/operator.json, key "kb"), with defaults.

  deny          path components that mark another team's repo, tooling or runs; matched case-insensitively against
                the resolved path's components (a sequence like "Compilers/Neon" matches consecutive components)
  public_hosts  the only hosts a `public` evidence URL may name (subdomains included)
  proof_citing_kinds  the record kinds another run writes when it uses a capability proof (arc/kb/proof.py); any other
                record that names a proof's gate record may withdraw it (a KB finding only when it contradicts it)

    {"gpu_cap": 5, "kb": {"deny": ["autoresearch-studio", "arstudio", "Compilers/Neon"],
                          "public_hosts": ["github.com", "huggingface.co", "arxiv.org"]}}
"""
from __future__ import annotations

import json

from arc import canonical, ledger

DEFAULTS = {
    "deny": ["autoresearch-studio", "arstudio", "Compilers/Neon"],
    "public_hosts": ["github.com", "huggingface.co", "arxiv.org", "docs.vllm.ai", "recipes.vllm.ai", "docs.sglang.ai",
                     "docs.nvidia.com", "developer.nvidia.com", "pytorch.org", "rocm.docs.amd.com", "modal.com",
                     "baseten.co"],
    "proof_citing_kinds": ["capability_enabled", "capability_skipped", "capability_plan"],
}


def settings() -> dict:
    """The operator's KB settings merged over the defaults (read on every call, like the GPU setting)."""
    try:
        op = json.loads(canonical.state("operator.json", ledger.ROOT).read_text()).get("kb") or {}
    except (OSError, ValueError):
        op = {}
    return {k: list(op.get(k, v)) for k, v in DEFAULTS.items()}
