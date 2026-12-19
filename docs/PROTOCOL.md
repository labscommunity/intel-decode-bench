# How we measure decode

Panther Lake Machine 1 (PTL 1) runs Ubuntu and uses the runner key `alpha`. Panther Lake Machine 2 (PTL 2) runs Windows 11 and uses `beta`. The commands below use these original keys to match the archived runs.

## Question and scope

One device is one complete PC running one model replica on its integrated GPU. Compare one accelerator in one NVIDIA instance, never a multi-GPU rack or a vendor peak. For each model and active stream count, how many independent Intel replicas would produce at least that many decoded tokens per second? The formula assumes enough independent work to keep every replica busy.

A single stream is a responsiveness measurement. Eight streams measure throughput under a specified load. Neither is a saturation claim. In a row with eight streams per device, N replicated PCs require 8N concurrent requests to realize the projected capacity. A fleet of replicas does not speed up the sequential generation of one answer. Serving a fixed total population of eight requests split across N PCs is another experiment.

## Core workload

- Cascadia v0.2.7 with bundled OpenVINO GenAI 2026.4.1. One rank, one whole model, explicit GPU, continuous batching at all loads. Maximum 16 sequences, 1 GB KV budget, 1,024 scheduled tokens per step. No draft model, speculative decode, prompt lookup or prefix cache. No driver, registry, power limit or service changes.
- The inputs are English text continuations. No images, tool calls or forced reasoning. The Gemma 4 exception uses its original one-turn, non-thinking prompt format after invalid raw completions. All other inputs are plain continuations. The client creates distinct planning briefs and appends a variable number of topical terms to reach exactly 512 tokens using the runtime's own token count. All prompt strings are stored. For the same model the other side must replay those strings verbatim and verify prompt length. Model-specific tokenizers can differ across models.
- Each request is temperature zero with a 256-token cap. Reject missing usage, early stops below the cap, empty text, incomplete streams, non-unit positive token increments, and insufficient overlap. The 32-token warm-up at each concurrency is stored separately with repetition −1. It never enters the reported statistics.
- For the Cascadia path, launch 1, 2, 4 and 8 simultaneous requests from a thread barrier on the worker host. Reverse load order on alternate passes, rotate prompt assignment and keep the model resident. Measure five cohorts for each load. The per-request timestamps include local serving and streaming overhead. No SSH or WAN latency enters the timer.
- The client timestamps each Cascadia SSE event carrying one new token with a monotonic clock. Zero-token events are ignored. Check the event count against the final usage. Retain output text, hashes, first-token time, total elapsed time and every token timestamp. Reference the [Cascadia streaming handler](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-api/src/lib.rs#L2945-L3060) and [OpenVINO engine](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L580-L604).

## Standalone models with separate embedding and language graphs

The [Cascadia loader](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L241-L255) rejects continuous batching for IRs with separate embeddings and language model files. For Gemma 4 12B and Qwen3.6 27B and 35B we use the [OpenVINO GenAI continuous batching API](https://docs.openvino.ai/2026/api/genai_api/_autosummary/openvino_genai.ContinuousBatchingPipeline.html) directly. The build is 2026.4.1.0-3408-ab01d1771e4, with the same Intel GPU target and scheduler limits. Qwen3.6 35B uses a 1 GB budget. Qwen3.6 27B and the Linux Gemma 4 run use on-demand allocation after 1 GB tests failed. The Windows Gemma 4 tests reserve 3 GB following a native crash on Lunar Lake with on-demand allocation. All cases disable prefix reuse. The script submits all requests before the first step with no images. It records one monotonic timestamp immediately after each scheduler step and associates it with every request that gained exactly one token that step. Multi-token steps fail. Token IDs and text are retained, with input and output lengths verified from the engine handle. A short calibration is outside the recorded warm-ups and measured cohorts.

These measurements are labeled **OpenVINO direct**. Their clocks exclude HTTP and streamed text delivery. They share a numerator, cohort schedule and timing rule with Cascadia, but the measurement boundaries differ. Compare systems within a model. Do not infer a serving overhead from two different model rows.

## Windows memory comparison

We preserved the first 35B sweep on PTL 2 at the [original commit](https://github.com/labscommunity/intel-decode-bench/tree/4c55e62/raw/beta-qwen35-ov) and in [the control folder](../raw/memory-control/beta-qwen35-ov). The registry value was read before the approved change, during the same boot as the original sweeps. The read-only [probe](../scripts/windows_budget.py) records memory on a single physical GPU using the same OpenVINO process as the diagnostic decodes. In the isolated Windows benchmark folder run `py/python.exe scripts/windows_budget.py` with the staged 35B files and original prompts. The optional `--idle` flag skips model loading. Neither the probe nor the timing scripts change OS settings or restart a PC.

After a verified idle restart with the new limit, run the same probe. Use `py/python.exe scripts/direct.py beta qwen35 --cache 1 --suffix=-commit85` for the new primary 35B sweep. For the separately analyzed 30B check run `py/python.exe scripts/run.py beta qwen30 --cache 1 --port 18835 --suffix=-commit85` on the same idle machine. Run one worker at a time. On the controller, use `scripts/import_run.py --memory-control` only for the two supplemental directories, original 35B and repeat 30B. Keep one primary directory per machine and model. The collector verifies both captures and derives [matched rates, gaps and output comparisons](../derived/memory-control.csv). The primary 30B run stays at the setting used for the two-PC study.

## Timing the same model through two Intel interfaces

For Qwen3 30B, time a second run through the direct OpenVINO step API on a PC that already completed a Cascadia run. Use the identical IR revision and input packet. Keep the GPU, 1 GB cache, 16 slots, 1,024 batched tokens, disabled prefix reuse, greedy decoding, request counts and output length unchanged. The two API paths can differ in batching, request submission, scheduling and serialization. Treat their difference as a sensitivity check. It cannot isolate the cost of HTTP or of the clocks alone. Use the streamed results for the primary estimate.

Run `ov/bin/python scripts/direct.py alpha qwen30 --cache 1 --suffix=-engine` in the isolated worker folder. The controller accepts this alternate curve only via `python3 scripts/import_run.py --engine-control STAGING/alpha-qwen30-ov-engine`. The build joins each direct point to the original streamed point on device, model revision, prompt and load before comparing against the reference. The Windows equivalent uses the local Python installation and the `beta` runner key for PTL 2.

## Prompt equivalence

The [workload packets](../workloads) contain the actual synthetic prompts, the 512 input IDs for each and hashes of both. We fit eight prompt lengths independently for each model. The OpenVINO tokenizer graph, the export's tokenizer JSON and the pinned original source tokenizer JSON must emit identical ID lists on these prompts. The packets can be regenerated with [workloads.py](../scripts/workloads.py) using [its requirements](../config/workload-requirements.txt). Validation compares them to stored prompts and checks server usage. This verifies tokenizer behavior for the test inputs. The Cascadia API does not return its input IDs. A shared model identifier or identical input tokens do not establish identical weight tensors.

## Numerator and timing

For a cohort let L be the latest first-token timestamp and R the earliest last-token timestamp. Count token timestamps in (L,R] for all requests, then divide the count by the duration in seconds. Every stream must contribute at least 70% of its possible post-first tokens. This excludes initial prefill, staggered startup and the final drain. There is no extrapolation from a sequential request to a batch. The result at one stream is exactly 255 divided by the time from its first to last token. Report the median of five cohort rates and their observed minimum and maximum.

A second metric, wall throughput, divides all generated tokens by the elapsed interval from earliest request start to last completion, including prefill. The per-stream share of the measured capacity is the aggregate divided by active streams. Time to first token is measured independently for each request. These different quantities have separate columns. See [NVIDIA's metric definitions](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) and [OpenVINO scheduling options](https://docs.openvino.ai/2025/api/genai_api/_autosummary/openvino_genai.SchedulerConfig.html). The shared-window metric here is specific to this study.

### Per-token diagnostics

The [gap table](../derived/token-gaps.csv) includes the 255 adjacent timestamp differences from each timed completion. It pools these intervals by primary device, model and concurrency and reports milliseconds. Percentiles use linear interpolation between ordered samples at rank `(N−1)p`, starting at rank zero. The table includes each response’s full decode span so that stalls before or after the common overlap are visible. At multiple streams a single scheduler step can contribute to several responses. Treat gaps as descriptive observations. Compute throughput from cohort windows, never from a median gap.

## Comparison rule

For an identified pair of samples with the same source model, prompt file, generated length, load and timing definition, divide the NVIDIA median by the Intel median, then round up once. Use unrounded values. Show a sensitivity range from the minimum GPU rate divided by the maximum PC rate through the maximum GPU rate divided by the minimum PC rate, rounding each up. These are empirical envelopes, not confidence intervals. Different weight formats must be identified as deployment comparisons. Never pool operating systems, boards, parameter counts or quantizations to hide a gap.

In the comparison tables, `ideal_fleet_tps` is the whole-PC count times that PC’s median rate. The `required_fraction` is the GPU target divided by this sum. For Qwen3 30B at eight streams, ten PTL 1 replicas have to retain 90.62% of their summed standalone rates. A hypothetical fleet at 90% would deliver 923.48 tokens/s and fall just short. A threshold describes the minimum efficiency needed, without claiming to have measured a fleet that large.

The standalone comparison measures throughput. [Equipment prices](COSTS_AND_SHARDING.md) are scenarios. The [separate sharding tests](SHARDING_PROTOCOL.md) use a remote client. We did not establish answer quality, energy use, peak capacity or routing efficiency. Some raw greedy continuations, especially Qwen3 14B, produce repetitive numeric lists. All timed streams still decode the full 256 tokens. Treat the inputs as a controlled synthetic workload. A single node cannot establish fleet scaling efficiency.

## Fixed request total

The calculator also holds the total number of requests fixed. It enumerates ways to distribute precisely that many simultaneous requests across identical PCs using observed loads of 1, 2, 4 and 8. It sums the corresponding per-PC medians, then selects the smallest feasible PC count. At one request only one PC can contribute. At eight requests with two PCs the only measured split is four plus four. A target exceeding the best such allocation is marked out of reach for the tested loads. These are ideal independent-replica projections. No interpolation, speculative decoding or within-response parallelism is assumed.

## NVIDIA reference

The CUDA side is a single physical GPU with MIG disabled or unavailable. Test one complete source checkpoint at a time in vLLM. Use 1,024 tokens of maximum context, 16 scheduler slots, at most 1,024 batched tokens per iteration, no prefix reuse, no speculative configuration and a single rank. vLLM manages its own GPU memory at a 0.94 budget fraction. With one 512-token prompt and 256 generated tokens per stream the context is comfortably within the limit.

Feed the exact ID arrays from the workload packet. Verify all returned input IDs, one new output ID per active engine update, full-length finish status and text. Each request is added before the first engine step. As with direct OpenVINO, measure steps on the host with a monotonic clock. Temperature, power, clocks, used memory and GPU utilization in the trace are point samples after each cohort. The untimed setup can overlap disk-only staging for a later model. The NVIDIA results are in a separate tree. H100 and GH200 use BF16 or MXFP4. The Quadro uses the official Qwen3 14B AWQ INT4 release with FP16 activations. Each is compared with the corresponding Intel INT4 export. The comparison includes differences in precision, runtime and timing boundary. It cannot isolate the effect of hardware alone.

## Larger GPU queues

The additional load study asks how much a reference rate at eight streams understates capacity at a larger queue. It is a separate sensitivity check on Qwen3 14B and Qwen3 30B-A3B Instruct 2507. Use the same source weights, engine, 512 input IDs, 256-token continuation and five repeats. Change the scheduler to 64 slots and 4,096 batched tokens. Measure 8, 16, 32 and 64 concurrent requests, with a 64-token warm-up per point so that prefill staggering has room to settle. The bank of eight exact input sequences repeats in order. No prefix blocks may be reused. Repeated texts can favor some expert routing patterns. The new eight-stream measurement controls for the changed scheduler. No point establishes saturation.

The separate load scenarios divide the larger-queue GPU median by the original eight-stream PC median. Different per-device loads answer a different question from the main study. The controller never inserts these rates into the equal-load summary.

The [scenario table](../derived/load-scenarios.csv) also fixes the total number of active requests on the fleet to the reference load. For this check the PCs use their primary scheduler at 1, 2, 4 or 8 streams. Every candidate stream count divides each GPU request total of 8, 16, 32 or 64. The highest per-stream rate therefore gives an attainable ideal sum by placing that many requests on every PC. No mixture of these tested loads can beat that sum, since its per-request average is a weighted average of their per-stream rates. The best split and its throughput are distinct from the columns holding every PC at eight streams.

### Matching the larger queues on PTL 1

A further control uses Cascadia on PTL 1 (Ubuntu). The worker and HTTP listener both admit 64 streams via `--cb-max-num-seqs 64` and `CASCADIA_API_MAX_CONCURRENT=64`. The worker schedules up to 4,096 tokens per step. We budget 6 GB of cache for Qwen3 30B and 9 GB for Qwen3 14B. With up to 64 copies of 512 prompt and 256 output tokens, an uncompressed two-byte KV estimate is 4.5 GiB and 7.5 GiB respectively. The estimate multiplies key and value tensors by layer count, KV head count, head dimension, token positions and element size. Actual runtime allocations can differ. Available host memory is checked before loading.

Each run uses the eight primary prompt strings in the same rotation as the GPU control. Workers generate 64 warm-up tokens and 256 timed tokens at concurrency 8, 16, 32 and 64. The five repeats, overlap check, shared window, prefix policy and full completion checks remain in force. Compare only the separate wider-scheduler medians. A projection at 64 streams per replica requires 64 times as many simultaneous requests as the whole-PC count.

When PTL 1 is idle, execute `python3 scripts/run.py alpha qwen30 --load-study` from the worker folder. Substitute `qwen14` for the dense control. Import the matching finished directory using `python3 scripts/import_run.py --pc-load STAGING/alpha-qwen30-load` on the controller. Rebuild with the verified NVIDIA load captures present.

## Two-PC validation

This section tests independent replicas. For a single model split across PCs, see [the sharding protocol](SHARDING_PROTOCOL.md) and [hardware prices](COSTS_AND_SHARDING.md).

For a physical scale check the controller opens one private SSH forward to a loopback Cascadia worker on each Panther Lake PC. A single monotonic client clock measures both sets of independent completions. This test includes LAN and SSH transport. There is no inter-host clock synchronization assumption. Each PC loads a complete copy. With 1, 2, 4 and 8 requests per PC there are 2, 4, 8 and 16 total requests, balanced between the hosts. The sixteen-stream case adds eight distinct prompts calibrated to the same 512-token length. Each paired packet extends the original eight prompts. We verified all 16 token sequences with the original tokenizer, export tokenizer and OpenVINO tokenizer graph. One complete PC handles its own half of the requests. A warm-up precedes the five full 256-token cohorts per load. Qwen uses 64 warm-up tokens. After two gpt-oss warm-ups with too little shared decode time, we extended only its unscored warm-up to 192 tokens. See [excluded attempts](EXCLUSIONS.md). Each stream must still contribute at least 70% of its post-first tokens in the shared interval.

Compare the median paired rate against the sum of the standalone medians for PTL 1 and PTL 2 at that load. Near agreement on two machines cannot validate linear scaling on ten or more. The paired rates stay separate from all single-device and leaderboard rows.

The first 192-token gpt-oss setup passed every warm-up. Later, a timed single-stream pair missed the common-window minimum by one token. We retained that full [attempt](../raw/excluded/pair-oss20-3). We [specified one confirmation](https://github.com/labscommunity/intel-decode-bench/blob/790662f/docs/PROTOCOL.md#two-pc-validation) with the unchanged 192-token setup after the dense control. The acceptance rule stays the same for both runs. The paired check is supplementary and never changes a standalone median.

Both Qwen models passed all four warm-ups and 20 timed cohorts. At eight requests on each PC, [the measured Qwen3 14B median](../derived/paired.csv) was 108.04 tokens/s. The 107.34 tokens/s sum of isolated medians lies inside the observed range of 106.68 to 108.24. The 0.7% difference provides no evidence of a benefit from adding network transport. The Qwen3 30B paired median was 197.89 tokens/s, 0.9% below its 199.71 tokens/s sum.

The [gpt-oss confirmation](../raw/pairs/oss20) passed all four 192-token warm-ups and 20 timed cohorts. At eight requests per PC it delivered 139.61 tokens/s, versus an isolated sum of 138.24. The five paired observations ranged from 137.18 to 141.70 tokens/s. The closest approach to the 70% minimum in a timed cohort was 187 of 255 tokens, or 73.3%, at one request per PC. That cohort remained in the sample. The successful confirmation measures throughput under a common decode interval. It does not establish that every attempt will maintain that overlap.

For a fresh test, stage the matching models, scripts and configuration on the two idle workers in the `intel-decode-bench` directory under each account’s home folder. Both workers must already pass their single-device checks. Use a controller with the corresponding individual results and no existing pair directory for the selected model.

~~~sh
python3 scripts/pair.py qwen30 --alpha LINUX_SSH_ALIAS --beta WINDOWS_SSH_ALIAS
~~~

Substitute the two trusted local SSH aliases. The controller binds only on loopback, measures the requests and stops its two workers after the final cohort. It checks both worker logs, binaries, model files, completions and per-token clocks before moving a finished capture into `raw/pairs/`. The other supported keys are `qwen14` and `oss20`. Rebuild after each accepted run. The controller and each worker honor their own `PAUSE` file. A worker also stops when the control stream ends or the safety time limit elapses.

## Prompt sensitivity

The Qwen3 14B raw prompt sometimes leads the model to enumerate numbers with no prose. All 256 output tokens are generated in these cases. The [text checks](../derived/output-checks.csv) count completions, distinct strings, strings with no ASCII letters, median distinct lowercased words using `[a-z]+` and median character lengths. They describe the workload only. They do not measure answer quality or correctness.

A separate Qwen3 14B control replaces the unfinished numbered list with the [official chat template](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/tokenizer_config.json) for one user turn and disables thinking. The body is adjusted to maintain 512 identical input token IDs across platforms. The rest of the protocol is unchanged. Each matched comparison uses the same prompt variant on both sides. The new packet and traces stay separate from the main table and the high-load study.

For a clean run, add `--chat-control` to `scripts/run.py alpha qwen14` and `scripts/reference.py h100 qwen14` on the respective machines. Copy the captures back to the controller, import with `--chat-control` for a PC or `--reference --chat-control` for a GPU, and rebuild. Each run must have an existing, verified primary curve for that device and revision.

In the primary 14B captures, 73 of 75 PTL 1 completions and all 75 H100 completions had no ASCII letters. After applying the chat template every PTL 1 completion contained at least 105 distinct lowercased words and every H100 completion contained at least 108 under the same counting rule. Throughput at eight streams changed by +1.85% on PTL 1 and −0.09% on H100. The [matched chat comparison](../derived/chat-capacity.csv) still projects to 13 PTL 1 replicas at one and eight streams against the H100. The 64-stream study uses the initial synthetic completion prompt and has no chat counterpart.

The same chat comparison on GH200 yielded 815.04 tokens/s at eight streams, within 0.04% of the raw continuation, while PTL 1 improved to 54.69. The rounded GH200 capacity estimate moved from 16 PCs to 15. On the Quadro, chat gave 282.91 tokens/s at eight streams and the estimate stayed at six PCs. At one stream per device, the Quadro comparison moved from eight independent PTL 1 replicas to seven. Integer counts near a boundary can change without a large shift in speed.

## Evidence archive

Importers decode Windows text as UTF-8 and store line endings as LF, the same format used by the private Git repository. Machine paths and discovery identifiers are removed from the logs. Numeric fields and token timings are preserved. The SHA-256 manifest describes the archived evidence. The verifier recomputes it before attempting an offline rebuild.

We checked 172 normalized files from 43 single-device runs, including two Windows memory controls, against the controller records. Each has a prompt file, event trace, worker log and configuration. We launched the first 30B worker directly on PTL 2. Its configuration came from the process capture and its log from the release executable. We compared the prompts and trace with a second copy from PTL 2 and reproduced the archived metadata and log from those original records. A separate comparison verified the pre-normalization digests of 104 transferred files from the three NVIDIA hosts and the guarded Lunar Lake node, including an unscored Lunar Lake attempt.
