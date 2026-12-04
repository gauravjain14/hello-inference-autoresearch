# The autoresearcher: the owner's specification

Written by the owner on 2026-12-03 (about 11:55 PST), in the owner's own words. Every agent and every stage works from
this file. "We" in it is the recursive autoresearcher app. Where another document disagrees, this one wins. Changes to
the owner's words are only made by the owner; the lead's working notes are below the line, marked as the lead's.

## The owner's words

> We have the resin engine. We try to run a model on it. There are two scenarios - we can run the model or we cannot run
> the model. If we cannot run the model due to lack of support, we add support - first versions across the stack -
> whether that's part in the inference stack or in the kernels stack. That is v0.
>
> We measure TTFT, ITL, (don't worry about prefix caching or spec-dec in v0). But other metrics of reelvance. We use a
> representative benchmark and we fix that. Till the last performance this is representative benchmark is fixed.
>
> v0.5 - full roofline analysis of the model, either the user gives the maximum number of gpus to run and then a full
> analysis what parallelism to do - tensor parllel, sequence parallel (long context needs it?), Data parallel attention,
> MoE expert parallel, wide EP, deep EP, whatever axes of parallelism exist. Full reasoning about why, projections of
> collective + communication overhead, etc all need to be acocunted. All of this changes if you 72 GPUs on an nvlink
> domain or H100/H200 configs where nodes are connected over PCIe. All this reasoning and analysis has to happen before
> anything. This works in close tandem with v1
>
> v1 - then we optimize. But what do we optimize in the first place - this is where we do profiling - whether that is
> torch profiler (not sure if resin supports it) or nsys + ncu and whatever is the best profiler. We profile all
> scenarios - scenarios can be default like max batch size, single user performance, short context, long context,
> particular dtype provided by the user or the default model dtype, and so on. We identify the gaps. What are the
> bottlenecks and where they are. CPU, GPU, scheduling, memory - it's a huge range of knobs and all need to be identified
> individually and correctly. This works in close tandem with v0.5. Certain back of the envelope calculations will
> require updating based on the analysis done or profiling done and vice versa. Either way - these are things that keep
> evolving as the code evovles, new traffic patterns emerge, they cause different parallelisms to operate best, and so
> on.
>
> v2 - everything is known. Now begin the optimizations. Generally individual kernels are optimized first. All the gaps
> on the GPU are closed. Individual kernels, fusing, aggressive and clever fusing like MoEs and routers or attnetiona nd
> what not. Most of these don't have to happen from scratch. Initially we might not have the kernel factory but over
> time as more models are optimized, more kernel variants will come. To kick start, it's fairgame to take starters from
> sglang or vllm if they exist but generally we know everything is underperforming. So that rigorous search has to be
> done by us. What hyper optimizations can and should be done, to what extent and which operatioins can be fused, where
> from fusion goign to megakernels is the best path forward and so on. Essentially the goal should be absolute zero waste
> on the gpu. Obviously, we keep brining optimizations into the inference stack to keep seeing how the e2e performance
> is evolving. This is all happening with a fixed yet properly representative benchmark. New models can have new
> attention, new moe, new quantization and what not - all need to be built
>
> v3 - if cpu overheads remain - any overheads remain - they are iterated and removed here. THis is also the place where
> megakernels would become obvious or rewrite of parts of the stack would be warranted. Like if python overhead is too
> much, what are the options - whether it's persistnent graphs, cuda graphs, or whatever it is. The goal is to leverage
> all that is iteratively built as new models and hardware come in but be optimized through and through. There should be
> no gaps at all. And certain core parts from the engine need to be tuned for a model or a hardawre, that is subclasses
> and doen. Essentially no holds barred but at the same time following the principles of templatizing. Reuse as much
> without compromosing on performance.
>
> v4 - New benchmark comes or continuous traffic comes, this happens recursively. Performance updates, kernel updates,
> engine stack updates. Essentially we never fall behind.
>
> Strategy remains the same, parts are reused as needed but goal is always the same. For post-training, this goes from
> just being a systems problem to an algorithms + architecture problem but that's product 2.
>
> *we in this is the recursive autoresearcher app.
>
> These are things that the autoresearcher doesn't get right in the first go - you handhold, you update insturctions, you
> nudge and more importantly you verify and correct. You make sure analysis is correct, performance is correct, everything
> is working as expected, and there are no misses, no misses at all. No more misses, no more lying, and the app has to have
> full visibility to me. And no compromises - no excuses, no saying that this cannot be done.
>
> and my instructions are detailedg guidelines but you obviously will be building and monitoring the autoresearcher so
> tweak them as needed. But in no world try to deviate from the goal. Goal is simple - autoresearcher allows anyone in the
> world the capability to run optimized inference without being exploited by companies. The same will be said for
> post-training soon.
>
> ... And rememer - there are already kernels and change syou have made so far. So they should be used as starting points
> as and where applicable.

## The lead's working notes (not the owner's words; the lead may change these)

- Nothing is done by hand and then called the product. A stage counts only when the app's own code runs it from a saved
  job and writes its result to the run's ledger. A person or the lead may fix the code between tries; each such fix is
  recorded as an intervention. The target for a run is zero.
- The benchmark is fixed per model at v0 and never changes after it: see `docs/benchmark_fixed.md`. No short modes, no
  overridden minimums, no changed settings. Profiling and kernel tests are not benchmarks and are never shown next to one.
- Every number says measured or calculated, with its file, commit and settings. Anything else is "not measured".
- Predictions are written before the run. A miss is recorded and the model is corrected.
- A stage ends with a gate that states what was checked and by whom. The lead checks the saved record before anything is
  reported to the owner.
