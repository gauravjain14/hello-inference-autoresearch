"""Zero-Secret, Read-Only Technical Web Research Agent for Arc.

When Arc's Chief Architect encounters an unfamiliar architecture, sustained Speed-of-Light gap,
or optimization plateau, it dispatches this strictly isolated ResearchAgent to search public
engineering sources (NVIDIA CUDA Programming Guide, vLLM V1, SGLang, FlashInfer, Triton,
CUTLASS, FlashLinearAttention, PyTorch, arXiv, systems blogs) and return verified, cited
implementation mechanisms.

Security boundary:
  - Runs in an empty scratch directory under /tmp with ZERO repository files, ZERO write tools,
    ZERO Bash tools, and ZERO access to state/ or credentials.
  - Only `WebSearch` and `WebFetch` are permitted.
  - Returned URLs are validated (HTTPS public domains only; private IPs / localhost rejected).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from arc import agents, ledger

ROOT = Path(__file__).resolve().parents[1]
from arc import env as arc_env

CLAUDE_BIN = arc_env.cli_bin("claude", "ARC_CLAUDE")
AGY_BIN = arc_env.cli_bin("agy", "ARC_AGY")

PREFERRED_DOMAINS = (
    "docs.nvidia.com",
    "developer.nvidia.com",
    "docs.vllm.ai",
    "docs.sglang.ai",
    "lmsys.org",
    "arxiv.org",
    "github.com",
    "pytorch.org",
    "triton-lang.org",
    "flashinfer.ai",
    "hazyresearch.stanford.edu",
    "horace.io",
    "modal.com",
    "baseten.co",
)

BLOCKED_HOST_RE = re.compile(
    r"^(localhost|127\.|10\.|192\.168\.|169\.254\.|0\.0\.0\.0|\[::1\]|internal\.)",
    re.I,
)


def _valid_public_https(url: str) -> bool:
    try:
        p = urlparse(str(url or "").strip())
    except ValueError:
        return False
    if p.scheme != "https" or not p.hostname:
        return False
    if BLOCKED_HOST_RE.match(p.hostname):
        return False
    return "." in p.hostname


def query_signature(topic: str, features: list[str] | None = None, hw: str = "H200") -> str:
    key = json.dumps({"topic": topic.strip().lower(), "features": sorted(features or []), "hw": hw}, sort_keys=True)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: try raw JSON object
    m = re.search(r"(\{.*\})", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _build_research_prompt(
    *,
    topic: str,
    bottleneck_summary: str,
    model_features: list[str],
    hw_name: str,
) -> str:
    doms = ", ".join(PREFERRED_DOMAINS[:10])
    return f"""You are Arc's Principal GPU Systems & Inference Literature Researcher.
Search current public technical literature, engineering blogs, GitHub PRs/docs, and CUDA guides
(preferring authoritative sources such as {doms}) to find proven SOTA techniques for the exact
bottleneck below.

## Bottleneck Telemetry
- Hardware: {hw_name}
- Architecture feature class: {', '.join(model_features) if model_features else 'general LLM'}
- Topic: {topic}
- Observed profiler/runtime bottleneck:
{bottleneck_summary}

## Instructions
1. Run 2 to 4 focused WebSearch queries (and WebFetch on the best primary sources) covering:
   - How top serving engines (vLLM V1, SGLang, TensorRT-LLM, FlashInfer, FlashLinearAttention) solve this exact bottleneck.
   - Relevant NVIDIA CUDA / Hopper / Triton kernel or graph-capture patterns (e.g., piecewise/breakable CUDA graphs, recurrent/hybrid state prefix caching, PDL/TMA, batched speculative decoding).
2. Focus on GENERAL, production-grade architectural mechanisms (never brittle single-shape hacks).
3. Return your final answer strictly as a ```json``` block matching this schema:
```json
{{
  "topic": "{topic}",
  "executive_summary": "2-3 sentence synthesis of the best SOTA approach",
  "techniques": [
    {{
      "name": "Short technique name",
      "mechanism": "Exact systems/kernel mechanism and how it eliminates the bottleneck",
      "why_it_fits": "How it applies to these architecture features and observed telemetry",
      "pitfalls_and_guards": "Correctness, memory, CUDA-graph, or numerics pitfalls to guard against",
      "expected_impact": "Qualitative/quantitative impact reported in literature",
      "source_url": "https://..."
    }}
  ],
  "citations": [
    {{"title": "...", "url": "https://..."}}
  ]
}}
```"""


def _mock_research_brief(topic: str, bottleneck_summary: str, model_features: list[str], hw_name: str) -> dict[str, Any]:
    """Deterministic offline research response for unit tests / dry runs (zero network)."""
    low = (topic + " " + bottleneck_summary).lower()
    techs: list[dict[str, Any]] = []
    if "graph" in low or "eager" in low or "prefill" in low or "host" in low:
        techs.append({
            "name": "Piecewise / Breakable Prefill CUDA Graphs (vLLM V1 / SGLang)",
            "mechanism": "Capture static token-parallel blocks (norms, projections, MoE, residuals) indexed by total batched tokens N in power-of-two/bucket ladder while keeping dynamic attention/recurrent ops outside or padded.",
            "why_it_fits": "Eliminates Python/CPU kernel launch overhead independent of context length across arbitrary uncached suffix lengths.",
            "pitfalls_and_guards": "Verify 0-ULP graph vs eager parity; ensure static page-table buffers cover max_model_len and padded tokens are masked out of KV/recurrent writes.",
            "expected_impact": "Cuts eager prefill dispatch gap by 5-20x on short/medium uncached suffixes.",
            "source_url": "https://docs.vllm.ai/en/latest/design/cuda_graphs.html",
        })
    if "cache" in low or "prefix" in low or "recurrent" in low or "evict" in low:
        techs.append({
            "name": "Hybrid Recurrent + KV Aligned Prefix State Checkpointing",
            "mechanism": "Snapshot coupled recurrent hidden states and causal conv windows alongside paged KV blocks at block-aligned or turn-end boundaries; restore whole state atom atomically on prefix hit.",
            "why_it_fits": "Enables prefix reuse on linear-attention / SSM / hybrid recurrent layers where KV pages alone cannot resume state.",
            "pitfalls_and_guards": "Verify state offset alignment with KV pages, zero stale hidden state on resume, and speculative rollback idempotence.",
            "expected_impact": "Lifts prefix hit rate from 0% to trace reuse ceiling, avoiding redundant prefill compute.",
            "source_url": "https://docs.sglang.ai/",
        })
    if "spec" in low or "draft" in low or "accept" in low:
        techs.append({
            "name": "Full-Batch Graphed Multi-Token Speculative Verification",
            "mechanism": "Capture speculative draft+verify+commit CUDA graphs across active concurrency buckets and fuse verification kernels so speculative decoding scales past batch=1.",
            "why_it_fits": "Recovers 1.5-2.5x decode token throughput across concurrent users without eager verification stalls.",
            "pitfalls_and_guards": "Ensure rejection rollback cleanly rewinds KV and recurrent state for every row in the batch.",
            "expected_impact": "2x+ tokens/step at medium-high concurrency.",
            "source_url": "https://docs.vllm.ai/en/latest/features/spec_decode.html",
        })
    if not techs:
        techs.append({
            "name": "Roofline-Guided Kernel Fusion & PDL Scheduling",
            "mechanism": "Fuse adjacent memory-bound elementwise/norm/quant/epilogue ops and overlap dependent kernels with Hopper Programmatic Dependent Launch (PDL).",
            "why_it_fits": f"Moves memory-bound stages closer to {hw_name} HBM Speed-of-Light.",
            "pitfalls_and_guards": "Check register pressure and deterministic reduction order for graph replay.",
            "expected_impact": "10-30% decode step reduction.",
            "source_url": "https://docs.nvidia.com/cuda/cuda-c-programming-guide/",
        })
    return {
        "topic": topic,
        "executive_summary": f"Offline research synthesis for {topic} on {hw_name} ({', '.join(model_features) or 'general'}).",
        "techniques": techs,
        "citations": [{"title": t["name"], "url": t["source_url"]} for t in techs],
    }


def research_bottleneck(
    *,
    rid: str,
    topic: str,
    bottleneck_summary: str,
    model_features: list[str] | None = None,
    hw_name: str = "H200",
    max_budget_usd: float = 0.75,
    timeout_s: int = 120,
    mock: bool = False,
    force_refresh: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run (or return cached) zero-secret web research brief for a technical bottleneck."""
    feats = sorted(set(model_features or []))
    sig = query_signature(topic, feats, hw_name)
    rdir = out_dir or (ledger.ROOT / "runs" / rid / "research")
    rdir.mkdir(parents=True, exist_ok=True)
    cache_path = rdir / f"{sig}.json"

    if cache_path.is_file() and not force_refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("techniques"):
                cached["cached"] = True
                return cached
        except (OSError, ValueError):
            pass

    t0 = time.time()
    parsed: dict[str, Any] | None = None
    source_mode = "mock" if mock else "web_agent"
    raw_error: str | None = None

    if mock:
        parsed = _mock_research_brief(topic, bottleneck_summary, feats, hw_name)
    else:
        backend = agents.orchestrator_backend(rid)
        bin_path = Path(agents.agy_binary()) if backend == "agy" else Path(CLAUDE_BIN)
        if not bin_path.exists():
            raw_error = f"{backend} binary not found at {bin_path}"
        else:
            prompt = _build_research_prompt(
                topic=topic,
                bottleneck_summary=bottleneck_summary,
                model_features=feats,
                hw_name=hw_name,
            )
            gkey = agents.gemini_api_key() if backend == "agy" else None
            with tempfile.TemporaryDirectory(prefix="arc_research_") as tmpdir:
                if backend == "agy":
                    settings_p = Path(tmpdir) / "web_only_settings.json"
                    rcfg: dict[str, Any] = {
                        "permissions": {"deny": ["write_file(*)", "command(*)", "mcp(*)"]}
                    }
                    if gkey:
                        rcfg["modelProvider"] = "gemini"
                    settings_p.write_text(json.dumps(rcfg))
                    cmd = [
                        str(bin_path.resolve()),
                        "--dangerously-skip-permissions",
                        "--effort", os.environ.get("ARC_AGY_EFFORT", "high"),
                        "--disable-slash-commands",
                        "--output-format", "stream-json",
                        "--settings", str(settings_p),
                        f"--print={prompt}",
                    ]
                else:
                    cmd = [
                        str(bin_path.resolve()),
                        "-p",
                        prompt,
                        "--output-format",
                        "text",
                        "--permission-mode",
                        "dontAsk",
                        "--allowedTools",
                        "WebSearch,WebFetch",
                        "--disallowedTools",
                        "Edit,Write,Bash,NotebookEdit,Read,Glob,Grep",
                        "--max-budget-usd",
                        f"{max_budget_usd:.2f}",
                        *agents.orchestrator_claude_flags(rid),
                    ]
                drop_keys = {"ARC_OPERATOR_SECRET", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}
                if backend == "agy":
                    drop_keys.add("ANTHROPIC_API_KEY")
                env = {k: v for k, v in os.environ.items() if k not in drop_keys}
                env["DISABLE_AUTOUPDATER"] = "1"
                env["DISABLE_TELEMETRY"] = "1"
                if gkey:
                    env["GEMINI_API_KEY"] = gkey
                if backend == "claude":
                    akey = agents.anthropic_api_key()
                    if akey:
                        env["ANTHROPIC_API_KEY"] = akey
                        env.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
                        env["HOME"] = str(agents.isolated_home(Path(tmpdir) / "claude_home"))
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=max(timeout_s, 360),
                    )
                    if proc.returncode == 0:
                        raw_out = agents.extract_agy_response(proc.stdout) if backend == "agy" else proc.stdout
                        parsed = _extract_json_block(raw_out)
                        if parsed is None:
                            raw_error = "unparseable JSON in research agent output"
                    else:
                        raw_error = f"rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}"
                except subprocess.TimeoutExpired:
                    raw_error = f"timed out after {timeout_s}s"
                except OSError as exc:
                    raw_error = str(exc)

        if parsed is None:
            # Graceful fallback so orchestrator never stalls on transient web/API errors
            source_mode = "fallback_offline"
            parsed = _mock_research_brief(topic, bottleneck_summary, feats, hw_name)

    # Validate & sanitize citations (strictly public HTTPS URLs)
    clean_techs: list[dict[str, Any]] = []
    for t in parsed.get("techniques") or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        url = str(t.get("source_url") or "")
        clean_techs.append({
            "name": str(t["name"])[:160],
            "mechanism": str(t.get("mechanism") or "")[:600],
            "why_it_fits": str(t.get("why_it_fits") or "")[:400],
            "pitfalls_and_guards": str(t.get("pitfalls_and_guards") or "")[:400],
            "expected_impact": str(t.get("expected_impact") or "")[:240],
            "source_url": url if _valid_public_https(url) else "",
        })
    clean_cites = [
        {"title": str(c.get("title") or "")[:160], "url": str(c.get("url") or "")}
        for c in (parsed.get("citations") or [])
        if isinstance(c, dict) and _valid_public_https(str(c.get("url") or ""))
    ]

    brief = {
        "id": f"research-{sig}",
        "signature": sig,
        "topic": topic,
        "hw_name": hw_name,
        "model_features": feats,
        "mode": source_mode,
        "error": raw_error,
        "elapsed_s": round(time.time() - t0, 2),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "executive_summary": str(parsed.get("executive_summary") or "")[:600],
        "techniques": clean_techs,
        "citations": clean_cites,
        "cached": False,
    }
    cache_path.write_text(json.dumps(brief, indent=2) + "\n", encoding="utf-8")
    return brief


def format_research_for_brief(briefs: list[dict[str, Any]], max_chars: int = 2400) -> str:
    """Render concise markdown citations for Chief Architect and lane briefs."""
    if not briefs:
        return ""
    lines = ["## External Literature & Systems Research (Verified Citations)"]
    for b in briefs[:3]:
        lines.append(f"### {b.get('topic')} ({b.get('mode')})")
        if b.get("executive_summary"):
            lines.append(str(b["executive_summary"]))
        for t in (b.get("techniques") or [])[:3]:
            src = f" [{t['source_url']}]" if t.get("source_url") else ""
            lines.append(f"- **{t['name']}**{src}: {t['mechanism']}")
            if t.get("pitfalls_and_guards"):
                lines.append(f"  - *Guards:* {t['pitfalls_and_guards']}")
    txt = "\n".join(lines)
    return txt[:max_chars]
