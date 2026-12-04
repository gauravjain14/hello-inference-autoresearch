# How inference companies reached $100M ARR, and what our app needs in order to sell fastest

Knowledge lane, 2026-12-03. The owner's goal: the fastest ramp in the industry to $100M ARR, and still accelerating after
that. This file holds public sources only; no project data was sent to any service.

Every number below is labelled by where it came from:
- **company**: the company's own announcement, filing or blog;
- **press**: a news report citing people familiar with the matter;
- **estimate**: a research firm's estimate (Sacra and similar), not disclosed by the company.

"Not published" means no source was found. Run rate (ARR) is the current month's revenue times 12. It is not audited, and
companies define it differently.

## 1. Revenue milestones

### Companies that sell inference or compute

| Company | Milestones (date, figure, kind of source) | Time from founding to ~$100M ARR |
| --- | --- | --- |
| **Modal** | about $50M ARR, Feb 2026 (press: [TechCrunch](https://techcrunch.com/2026/02/11/ai-inference-startup-modal-labs-in-talks-to-raise-at-2-5b-valuation-sources-say/)); over $300M annualized at the Series C, May 2026 (press, via [The Next Web](https://thenextweb.com/news/modal-750m-series-d-15-75bn-valuation)); over $1B run rate on 2026-10-14 (company, Series D at $15.75B; [The Next Web](https://thenextweb.com/news/modal-750m-series-d-15-75bn-valuation)). Sandboxes for AI agents is about $300M of that (press) | Founded 2021. Went from ~$50M to over $1B in about 8 months, the fastest ramp found |
| **Fireworks AI** | over $280M annualized revenue on 2025-10-28 (company, [Series C](https://fireworks.ai/blog/fireworks-ai-series-c-funding)); over $1B run rate on 2026-07-15, 5x a year earlier (company, [Series D](https://fireworks.ai/blog/series-d-announcement); [CNBC](https://www.cnbc.com/2026/07/16/fireworks-nvidia-cloud-ai-startup-value.html)). Tokens per day: over 10T (Oct 2025), over 40T (Jul 2026) | Founded 2022. The date it crossed $100M is not published by the company |
| **Together AI** | about $30M annualized, Feb 2024; over $100M, Feb 2025 (press: Bloomberg, via [SiliconANGLE](https://siliconangle.com/2025/02/20/together-ai-raises-305m-ai-optimized-public-cloud/)); about $1B, Feb–Mar 2026 (estimate and press: [Sacra](https://sacra.com/c/together-ai/), The Information) | Founded 2022. About 2.7 years |
| **Baseten** | revenue up about 20x year on year, Jun 2026 (company, [Series F release](https://www.businesswire.com/news/home/20260622645563/en/)); annualized revenue 3x since June, Dec 2026 (company claim reported in Series G coverage, $3B at $30B, e.g. [The Inference](https://theinference.org/article/baseten-prices-a-3-billion-round-at-up-to-30-billion-a-day-after-tsg-marked-it-at-13-billion)). Dollar ARR is not published by the company. Estimates: about $200M in Dec 2025, about $600M in Mar 2026 ([Sacra](https://sacra.com/c/baseten/)) | Founded 2019. Crossing date not published |
| **DeepInfra** | over $100M ARR and over $105M run rate, about 14x year on year, 2026-09-29 (company, [press release](https://www.storagenewsletter.com/2026/10/05/deepinfra-surpasses-100m-arr-triples-token-volume/)). Tokens per week: about 5T (May 2026), 22T (Sep 2026) | Crossed $100M in Sep 2026 |
| **CoreWeave** | revenue $16M (2022), $229M (2023), $1.9B (2024) (company, [S-1](https://www.sec.gov/Archives/edgar/data/1769628/000119312525044231/d899798ds1.htm)). Microsoft was 62% of 2024 revenue | Crossed $100M during 2023 |
| **Cerebras** | revenue $78.7M (2023), $290.3M (2024), $510M (2025) (company, [S-1](https://www.sec.gov/Archives/edgar/data/2021728/000162828026025762/cerebras-sx1april2026.htm)). 86% of 2025 revenue came from MBZUAI (62%) and G42 (24%). Hardware was about 70% of revenue | Mostly hardware sales to two customers |
| **Groq** | about $90M in 2024 (estimate, [Sacra](https://sacra.com/research/groq)). 2025 guidance cut from over $2B to over $500M (Sacra); about $100M around Dec 2025 per two sources ([Forbes](https://www.forbesafrica.com/current-affairs/2026/03/23/sometimes-you-dont-want-a-gpu-groq-cofounder-explains-whirlwind-deal-with-nvidia-2)). Nvidia licence plus hires, $13B at closing plus $4B within a year (company, [Nvidia annual report](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000038/a2026-annualxreportxwebxfi.pdf)) | Speed leader, but revenue fell far short of its projections |
| **Lambda** | about $425M (2024), about $700M (2025), $760M run rate at the end of 2025 (estimate, [Sacra](https://sacra.com/c/lambda-labs/)) | GPU cloud |
| **Anyscale** | about $100M trailing revenue at sale (estimate, [Multiples](https://multiples.vc/private-comps/anyscale)). Agreed to join Nscale on 2026-07-30 (company, [blog](https://anyscale.com/blog/anyscale-signs-definitive-agreement-to-join-nscale)); about $1.65B (press) | |
| **Replicate** | revenue not published. Cloudflare agreed to acquire it on 2025-11-17 (company, [Cloudflare](https://www.cloudflare.com/en-gb/press/press-releases/2025/cloudflare-to-acquire-replicate-to-build-the-most-seamless-ai-cloud-for-developers/)) | |

### Companies that sell optimization software, compilers or engines

| Company | What was published | Outcome |
| --- | --- | --- |
| **OctoAI** (TVM compiler, then serving) | revenue in the "low" to "significant single-digit millions" (press: The Information; an investor quoted by [GeekWire](https://www.geekwire.com/2024/chip-giant-nvidia-acquires-octoai-a-seattle-startup-that-helps-companies-run-ai-models/)) | Acquired by Nvidia, Sep 2024, for about $165M (press), or over $250M with retention pay (press). Its last valuation was $900M (2021) |
| **Deci** (model optimization) | ARR of "several million dollars" (press, [Calcalist](https://www.calcalistech.com/ctechnews/article/bkj6phggr)) | Acquired by Nvidia, May 2024, for about $300M (press estimate) |
| **Neural Magic** (vLLM, quantization) | revenue not published | Acquired by Red Hat, announced Nov 2024; price not disclosed ([Red Hat](https://redhat.com/en/about/press-releases/red-hat-acquire-neural-magic)) |
| **CentML** (serving optimization) | revenue not published | Acquired by Nvidia, Jun 2025, for over $300–400M (press, [The Logic](https://thelogic.co/news/exclusive/nvidias-deal-centml-us400m/)) |
| **Modular** (Mojo, MAX) | revenue not published | $250M at $1.6B, Sep 2025 (company, [Modular](https://modular.com/blog/modular-raises-250m-to-scale-ais-unified-compute-layer)) |
| **Inferact** (the vLLM company) | revenue not published | $150M seed at $800M, Jan 2026 (press, [TechCrunch](https://techcrunch.com/2026/01/22/inference-startup-inferact-lands-150m-to-commercialize-vllm/)) |
| **RadixArk** (the SGLang company) | revenue not published | $100M seed at $400M, May 2026 (company release, [SiliconANGLE](https://siliconangle.com/2026/05/05/nvidia-amd-back-100m-round-ai-tooling-startup-radixark/)) |

**What the two tables show:**
- Every company with a published $100M+ run rate charges for usage on capacity it runs: tokens, GPU-hours, or
  sandbox-seconds.
- No company that sells optimization alone (software, compiler or engine) has published revenue above single-digit
  millions.
- The two that published something (OctoAI, Deci) were acquired for $165M–$300M. Neural Magic and CentML were acquired
  with no revenue published.

## 2. What drove each ramp

| Driver | Evidence |
| --- | --- |
| **A few heavy AI-native users** | "As of last year, about half of Fireworks' revenue came from AI coding startup Cursor" ([CNBC](https://www.cnbc.com/2026/07/16/fireworks-nvidia-cloud-ai-startup-value.html)). Microsoft was 62% of CoreWeave's 2024 revenue (S-1). Two customers were 86% of Cerebras' 2025 revenue (S-1). Baseten's net dollar retention has stayed "above 400%" (press, Series G coverage) |
| **Speed on one specific workload** | Cursor's Fast Apply on Fireworks runs at about 1,000 tok/s using speculative decoding: about 13x vanilla inference and about 9x its earlier GPT-4 setup (company: [Fireworks](https://fireworks.ai/customers/cursor-fast-apply-speculative-decoding), [Cursor](https://cursor.com/blog/instant-apply)) |
| **Customization** | "More than 95% of those tokens come from models specialized on customers' proprietary data" (Fireworks, Series D). Fireworks offers fine-tuning, RL and evaluation (Series C). OpenEvidence runs "billions of custom, fine-tuned LLM calls per week" at Baseten (company case study) |
| **Speed claims against open engines and other providers** | Together: up to 3x faster than TGI and vLLM (Nov 2023), 4x vLLM decode throughput (Jul 2024) (company, [v1](https://www.together.ai/blog/together-inference-engine-v1), [v2](https://together.ai/blog/together-inference-engine-2)). Fireworks: "up to 40x faster" and "8x reduction in cost compared to other providers" (Series C). Baseten: DeepSeek V4.1 Flash Fast at 991 output tok/s on Artificial Analysis (company, [blog](https://www.baseten.co/blog/how-to-make-flash-models-even-faster-optimizing-deepseek-v41-flash-1017-fast/)), plus the open-source deepseek-ultrafast engine |
| **Price** | "Our cost compared with the equivalent-quality closed model is five to 10 times cheaper" (Fireworks CEO, CNBC). DeepInfra owns its GPUs in eight US data centres (company, [Series B](https://deepinfra.com/blog/deepinfra-series-b)) |
| **Speed alone is not enough** | Groq led Artificial Analysis on speed (241 tok/s, Feb 2024; [HPCwire](https://www.hpcwire.com/aiwire/2024/02/13/groq-shows-promising-results-in-new-llm-benchmark-surpassing-industry-averages/)) and drew millions of developers (company; counts vary). Its revenue was about $90M (2024, estimate) and about $100M around Dec 2025 (press), against a projection of over $2B. Sacra attributes the shortfall to data-centre capacity |
| **Agent workloads** | Coding grew from about 11% of OpenRouter tokens in early 2025 to over 50% in late 2025 ([OpenRouter / a16z State of AI](https://openrouter.ai/state-of-ai)). Sandboxes for agents is about $300M of Modal's run rate (press) |
| **Model coverage** | Fireworks: "hundreds of state-of-the-art open-source models" (Series C). DeepInfra: "150+ open-source models" (Series B). Enterprise leaders want "direct access to the latest model with the best performance as soon as it's available" ([a16z, Jun 2025](https://a16z.com/ai-enterprise-2025/)) |
| **GPU capacity and dedicated deployments** | Most of Together's revenue is GPU rental; the per-token API is about 30–40% (estimate, Sacra). Baseten sells Dedicated Inference (company). CoreWeave and Lambda are capacity businesses |
| **Distribution** | Fireworks through Microsoft, a partnership from March 2026: "Through Microsoft we can get much bigger reach" (CNBC). OpenRouter routes to 80+ providers |
| **Enterprise readiness** | DeepInfra: "zero data retention, SOC 2 and ISO 27001 certified" (Series B). For enterprises, security and cost "have gained ground on overall accuracy and reliability" (a16z) |

## 3. What customers pay for, and how they evaluate

- **Who buys.**
  - AI-native application companies, through their infrastructure teams, are the largest early buyers (Cursor, Notion,
    Perplexity, Cognition, Abridge, OpenEvidence; customer lists from Fireworks and Baseten).
  - Enterprises are next. Their LLM spend now comes from "centralized IT and business unit budgets"; innovation budgets
    fell to 7% of LLM spend. Leaders expected about 75% spend growth over the next year (a16z, Jun 2025).
- **What they pay for.**
  - Tokens on serverless APIs, priced per token.
  - Dedicated deployments, priced per GPU-minute or GPU-hour.
  - Reserved clusters.
  - Hosted fine-tuning or RL.
  - Sandbox compute.
  - No company in section 1 publishes revenue from selling optimization alone.
- **How they evaluate.**
  - Enterprises use "disciplined evaluation frameworks"; external benchmarks are a first filter, but "you still need to
    assess yourself" (a16z).
  - Switching costs rise with agentic workflows (a16z).
- **Benchmarks the market cites.**
  - **Artificial Analysis** ([methodology](https://artificialanalysis.ai/methodology/performance-benchmarking)): output
    tokens per second per request, time to first token, and price per provider and model. Providers cite their rank there
    (Groq in 2024, Baseten in 2026).
  - **SemiAnalysis InferenceX**
    ([about](https://inferencex.semianalysis.com/blog/inferencemax-open-source-inference-benchmarking)): open, rerun
    continuously; throughput per GPU against interactivity, tokens per dollar of TCO, and tokens per megawatt. Most
    useful for choosing hardware and serving stacks.
  - **LM Arena**: model quality (a16z).
  - **Self-published "Nx faster than vLLM" claims** (Together) are company figures only. No independent check of them was
    found.

## 4. Product capabilities our app needs in order to sell fastest, ranked

Ranked by how directly each one maps to the drivers of the fastest published ramps. "Today" is measured state on main
(ee65e056), with its record.

1. **Charge for the win as usage, not as a report or a licence.** Deliver the optimized engine as a running endpoint, in
   our cloud or the customer's, metered per token or GPU-hour.
   - Evidence: every $100M+ ramp in section 1 is usage-based. Optimization-only companies stayed at single-digit
     millions and were sold.
   - Today: the app builds a release and deploys it on Modal behind auth (`docs/deploy.md`). There is no metering,
     billing, multi-tenant serving or SLA. The business model is the owner's call.
2. **A measured win over vLLM and SGLang on the customer's model, GPUs and traffic, at their latency target, in hours.**
   - Evidence: the "assess yourself" rule (a16z). The Cursor Fast Apply result (13x on one workload). Together and
     Fireworks sold on speed against open engines and other providers.
   - Today: no win yet. DeepSeek-V4.1-Flash on 4x H200, fixed benchmark at 16 users, 2026-12-03 18:52 (record:
     `runs/fixedbench-deepseek-v4-1-flash-h200x4-1203/ledger/benchmark.jsonl`):

     | Metric | Ours | InferenceX's published vLLM TP4 point (id 447775) |
     | --- | --- | --- |
     | Throughput per GPU | 18,206 tok/s | 26,463 tok/s |
     | Interactivity, median | 77.0 tok/s/user | 189 tok/s/user |
     | TTFT, median | 0.55 s | 0.27 s |

     - Our own vLLM run at the same load did not finish (disk full).
     - The Inkling fixed-benchmark job failed (TypeError, same ledger folder for Inkling).
     - The DeepSeek work started on 2026-12-01 (`runs/dsv41-h200`), so it is days per model, not hours.
3. **Reports in the numbers buyers already read, reproducible from a record.**
   - Evidence: Artificial Analysis and InferenceX are what providers cite and buyers filter on.
   - Today: the fixed benchmark is InferenceX AgentX in official mode (`docs/benchmark_fixed.md`), and every number has
     a record and a verifier (`docs/verification_log.md`). Not computed today: price per million tokens, tokens per
     dollar of TCO, and Artificial-Analysis-style per-request output speed.
4. **Serve the customer's own fine-tuned or specialized models, and post-train them.**
   - Evidence: over 95% of Fireworks' 40T tokens/day come from specialized models. OpenEvidence's fine-tuned calls run at
     Baseten. Modal and Baseten are adding RL and post-training.
   - Today: post-training is product 2 in `docs/researcher_spec.md` and is not built. Serving a fine-tuned checkpoint of
     a supported architecture is not measured.
5. **New models on day 0, with nobody helping.**
   - Evidence: enterprise leaders want the latest model "as soon as it's available" (a16z). Coverage claims of 150+ and
     "hundreds" of models.
   - Today: v0 bring-up is a stage of the app. DeepSeek and Inkling needed agents and lead interventions over days. The
     portable test (a fresh machine and a new 4-GPU model) has not run; its lane is paused.
6. **Agent workloads first: long multi-turn prompts, prefix reuse, coding.**
   - Evidence: coding is over 50% of OpenRouter tokens. Modal's sandboxes are about $300M.
   - Today: aligned. The fixed benchmark is AgentX, a coding-agent trace. Prefix reuse is on (cache hit rate 0.937 at 16
     users in the record above). The host-memory tier is unmeasured on equal engines.
7. **Lowest cost per token at a stated speed.**
   - Evidence: "five to 10 times cheaper" than closed models (Fireworks). Cost gained weight with enterprises (a16z).
   - Today: we measure tok/s per GPU at each load, which converts directly to cost. No price is computed, and we are
     below vLLM at 16 users.
8. **Any hardware.**
   - Evidence: InferenceX publishes NVIDIA and AMD results side by side. Modular raised on running across hardware.
     RadixArk works with Google on TPUs.
   - Today: H200 only. Resin's own runners target Blackwell. No AMD or TPU work.
9. **Enterprise readiness: security, compliance, reliability.**
   - Evidence: DeepInfra leads with SOC 2, ISO 27001 and zero data retention. Security gained weight (a16z).
   - Today: auth on the serving endpoint and versioned rollback (`docs/deploy.md`). No certifications and no SLA.
10. **Distribution.**
    - Evidence: Fireworks through Microsoft; OpenRouter's 80+ providers.
    - Today: none.

Two cautions the evidence also gives:
- **Revenue concentration.** About half of Fireworks' 2025 revenue came from one customer, and 86% of Cerebras' came from
  two.
- **Developers are not revenue.** Groq had millions of developers and about $100M of revenue.
