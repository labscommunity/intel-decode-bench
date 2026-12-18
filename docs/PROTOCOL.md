# How we measure decode

## Question and scope

One device is one complete PC running one model replica on its integrated GPU. Compare one accelerator in one NVIDIA instance, never a multi-GPU rack or a vendor peak. For each model and active stream count, how many independent Intel replicas would produce at least that many decoded tokens per second? The formula assumes enough independent work to keep every replica busy.

A single stream is a responsiveness measurement. Eight streams measure throughput under a specified load. Neither is a saturation claim. In a row with eight streams per device, N replicated PCs require 8N concurrent requests to realize the projected capacity. A fleet of replicas does not speed up the sequential generation of one answer. Serving a fixed total population of eight requests split across N PCs is another experiment.

## Design fixed before summarizing runs

- Cascadia v0.2.7 with bundled OpenVINO GenAI 2026.4.1. One rank, one whole model, explicit GPU, continuous batching at all loads. Maximum 16 sequences, 1 GB KV budget, 1,024 scheduled tokens per step. No draft model, speculative decode, prompt lookup or prefix cache. No driver, registry, power limit or service changes.
- The inputs are English text continuations. No vision input, chat formatting, tool calls or forced reasoning. The client creates distinct planning briefs and appends a variable number of topical terms to reach exactly 512 tokens using the runtime's own token count. All prompt strings are stored. For the same model the other side must replay those strings verbatim and verify prompt length. Model-specific tokenizers can differ across models.
- Each request is temperature zero with a 256-token cap. Reject missing usage, early stops below the cap, empty text, incomplete streams, non-unit positive token increments, and insufficient overlap. The 32-token warm-up at each concurrency is stored separately with repetition −1. It never enters the reported statistics.
- Launch 1, 2, 4 and 8 simultaneous requests from a thread barrier on the worker host. Reverse load order on alternate passes, rotate prompt assignment and keep the model resident. Measure five cohorts for each load. The per-request timestamps include local serving and streaming overhead. No SSH or WAN latency enters the timer.
- The client timestamps each Cascadia SSE event carrying one new token with a monotonic clock. Zero-token events are ignored. Check the event count against the final usage. Retain output text, hashes, first-token time, total elapsed time and every token timestamp. Reference the [Cascadia streaming handler](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-api/src/lib.rs#L2945-L3060) and [OpenVINO engine](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L580-L604).

## Numerator and timing

For a cohort let L be the latest first-token timestamp and R the earliest last-token timestamp. Count token timestamps in (L,R] for all requests, then divide the count by the duration in seconds. Every stream must contribute at least 70% of its possible post-first tokens. This excludes initial prefill, staggered startup and the final drain. There is no extrapolation from a sequential request to a batch. The result at one stream is exactly 255 divided by the time from its first to last token. Report the median of five cohort rates and their observed minimum and maximum.

A second metric, wall throughput, divides all generated tokens by the elapsed interval from earliest request start to last completion, including prefill. The per-stream share of the measured capacity is the aggregate divided by active streams. Time to first token is measured independently for each request. These different quantities have separate columns. See [NVIDIA's metric definitions](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) and [OpenVINO scheduling options](https://docs.openvino.ai/2025/api/genai_api/_autosummary/openvino_genai.SchedulerConfig.html). The shared-window metric here is specific to this study.

## Comparison rule

For an identified pair of samples with the same source model, prompt file, generated length, load and timing definition, divide the NVIDIA median by the Intel median, then round up once. Use unrounded values. Show a sensitivity range from the minimum GPU rate divided by the maximum PC rate through the maximum GPU rate divided by the minimum PC rate, rounding each up. These are empirical envelopes, not confidence intervals. Different weight formats must be identified as deployment comparisons. Never pool operating systems, boards, parameter counts or quantizations to hide a gap.

This benchmark does not measure quality, cost, energy, distributed latency, peak server capacity or request routing. It includes only the replicas actually exercised. A single node cannot establish fleet scaling efficiency.
