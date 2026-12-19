# Reproducing the distributed measurements

The [reader’s guide](COSTS_AND_SHARDING.md) covers the purchase assumptions and interpretation. This protocol concerns **one model split by decoder layer**. The earlier [two-PC throughput test](PROTOCOL.md#two-pc-validation) launched separate independent copies.

## Reading the evidence offline

Use `python3 scripts/verify.py` with the [report requirements](../config/report-requirements.txt). It rebuilds all reports in temporary storage. The separate [audit](../scripts/audit.py) recomputes decode rates from integer token clocks and reprices the fleets with rational arithmetic. It never connects to a host.

- [Primary models](../config/models.json), [additional 70B model](../config/shard-extra.json) and [engine releases](../config/engine.json) pin revisions and file digests. [Source checks](../raw/sharding/exports/verification.log) record successful staging and exporter digests.
- Each new [placement run](../raw/sharding) includes `run.json` for release and workload identity, `stages.json` for layer counts and file digests on the participating machines, `events.jsonl` for unmodified client events, and diagnostic excerpts from each worker. The original log hashes are in the run record. Excerpts omit machine identifiers, bind addresses, SSH noise and terminal markup.
- Each client file contains the 32-token warm-up followed by five independent 256-token requests. Prompt indices 0–4 use the corresponding [workload](../workloads). The warm-up uses index 0. The application reports one token increment per accepted stream event. Validation requires complete text, output digests, monotonic timestamps, successful stage startup, a zero warm prefix, the correct input and output counts and the expected GPU binaries on each participant.
- Raw timestamp units are microseconds on a single client clock. For one stream, divide 255 by the time in seconds between the first and last token. Summarize the five trials with the median and observed extremes. Wall throughput and time to first token are in the [trial export](../derived/sharding-trials.csv). Latency includes the controller’s connection to PTL 1.
- The [output diagnostics](../derived/sharding-output-checks.csv) count distinct replies and English-word coverage. All five Gemma answers have identical output digests across the peer and relay paths. This checks the transport control without inferring task accuracy.
- The [side-by-side comparison](../derived/placement-comparison.csv) gives both medians, ranges and the percentage change from one PC to a split. Its `identical_responses` column compares each complete decoded string against the other layout for the same prompt, excluding warm-up. A change in a single character counts as a difference. Exact agreement cannot establish task accuracy. Llama 70B has no measured one-PC baseline.
- The [sharding summary](../derived/sharding.csv) keeps the direct peer series, the one-PC controls, the relay and chat checks and historical results in different rows. It does not enter the standalone leaderboard, primary counts or H100 cost arithmetic.

## Hardware and serving path

Panther Lake Machine 1 (Ubuntu) owns the first consecutive decoder layers. Panther Lake Machine 2 (Windows 11) owns the last layers. Both use X7 358H, Arc B390 and 32 GB DDR5-4800. PTL 2 retained its previously approved 85% shared GPU setting. The one-PC reference column always refers to PTL 1. In the sharding experiment this is a dedicated retest with the same Cascadia GPU engine and client as the split. See [host notes](HOSTS.md) for drivers and the earlier memory sweep.

The controller uses SSH for process control, a loopback forward for the completions API and a single client clock. For the main series, the two local forwarding endpoints send activations and returned token IDs between the two preconfigured Tailscale peers. The tail opens one connection to the head’s Tailscale address on port 19276. The head checks the source IP, accepts one connection and closes the listener. Local worker ports are 19273 for the API and 19274–19275 for the stages. The controller stays out of the interstage link. The Gemma relay control carries the interstage connection via the controller’s SSH forwards. No agent, cloud node or model server is repurposed.

Use idle authorized machines only. Both workers check process lists, pause markers and available memory. The Linux side checks the render client and new terminal activity. The Windows side checks interactive users. Each supervisor only stops its own child and has a 30-minute deadline. Placing a `PAUSE` file in the benchmark root also tells the scripts to exit. Keep transfers, exports and hashing outside the timed interval.

## Why one active reply

The staged [Qwen3.6 engine](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/qwen36.rs#L1-L12) uses greedy generation with batch size one. The stateful [OpenVINO stage path](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/runtime.rs#L2091-L2101) in these exports takes one pending task when the active slot is empty. Concurrent submissions could wait in a queue. We report the measured one-reply performance of these splits. Use the [capacity data](../derived/capacity.csv) for concurrent standalone copies and the dedicated Inkling study for its own pipelined concurrency.

## Inputs and controls

The primary six models submit the same text as in the original 512-token packets. The 70B packet uses the matching community tokenizer and one explicit beginning-of-text token. The API’s legacy [completion handler](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-api/src/lib.rs#L2797-L2815) sets thinking off. The [Qwen3.6 worker](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/qwen36.rs#L717-L738) adds a non-thinking suffix, yielding 517 engine tokens on 27B and 35B. Neither row is a matched-ID H100 comparison. The one-PC and two-PC Qwen3.6 controls both use 517 engine tokens. The other engines log 512 input tokens. For multi-rank requests the generic worker can report zero prompt tokens through the API. We preserve that field and require the actual worker count for every request.

The generic graph export keeps all operators in each dense or MoE layer together. It validates state ownership across layers and uses the original tokenizer. Gemma 4 12B’s unified graph lacks an optional per-layer embeddings export. The small [exporter patch](../scripts/gemma12-unified.patch) skips this optional file only when the graph has no corresponding input. The Qwen3.6 models use the upstream surgery tool. All workers run unmodified v0.2.7 binaries. The exports and resulting rates are research measurements. We have not established numerical equivalence across engines or production support for every export.

## The GPT-OSS attention operation

The original GPU plugin failed to compile the six-input attention operator in the staged GPT-OSS graphs. For both placement tests the [exporter](../scripts/shard_export.py) follows [OpenVINO’s opset 13 definition](https://docs.openvino.ai/nightly/documentation/openvino-ir-format/operation-sets/operation-specs/sequence/scaled-dot-product-attention.html). It applies the scale and additive mask, appends one learned per-head sink logit, takes a joint softmax, drops the extra probability and multiplies by the values. The 24 decoder layers keep their original INT4 weights and key/value states. The expansion can change the kernels and their speed.

The [isolated operation test](../scripts/check_sink.py) takes the first attention block’s scale and sink from the pinned graph. Four deterministic examples include prefill and cached decode with full or sliding-window masks. Relative to the original six-input operation in CPU FP32, the maximum absolute difference was below 0.000001 for the explicit CPU graph and 0.00283 for the GPU. The [record](../raw/sharding/exports/oss-attention.json) gives each result. This checks one operation. It does not establish model-level accuracy. The independent-copy study still uses the original continuous batching path.

## Matched one-PC controls

The one-PC controls answer how much throughput changes when the same staged engine moves from one physical PC to two. All 30 one-PC requests use the same five prompt indices, client clock, API, generation settings, OpenVINO version and original model artifacts as the paired trials. In particular the client still runs remotely. The one-PC medians in the sharding section differ from the original independent-copy experiment using the continuous-batching or direct step APIs.

- For Qwen3.6 27B and 35B, the [single-process Cascadia path](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/qwen36.rs#L508-L532) loads both exported stages on PTL 1. We compare their file digests to the peer runs. We disable the process prefix cache with `--prefix-cache-gb 0`. A plus sign in the layer column denotes two local groups in one process. A slash denotes successive machines.
- For the generic OpenVINO runtime we export a single stage covering every layer. Gemma uses the same pipeline slicer with one stage because its standard single-stage command produces a flat GenAI model. The input, state and logits settings match the two-stage setup. The one-stage graph can compile differently from the two partial graphs. The rate difference includes runtime and device-placement effects as well as communication.
- No such control is attempted on the 32 GB PC for the 37.67 GB Llama weight file. Its one-PC fields and percent change are deliberately blank.

## Sensitivity to generated text

All five timed responses on each layout count toward its main median. We also checked whether different decoded text changed the conclusion. We matched responses at each prompt index by the SHA-256 digest of the full text. The independent audit compares strings directly. The separate `same_text_*` columns in the [comparison table](../derived/placement-comparison.csv) keep only matching pairs.

For gpt-oss-20b, prompt indices 0, 1 and 4 matched exactly. On these three prompts the one-PC and two-PC medians were 18.06 and 12.54 tok/s, a 30.6% decline. Using all five produced 18.08 and 12.54 tok/s, also a 30.6% decline. We cannot attribute the two text differences to a particular processing stage. Exact text is a consistency check and does not measure answer accuracy.

## Repeating a run

These commands are an operator guide for **new** captures. Use isolated directories and an already configured Linux/Windows pair. Allow storage for both the original model and exported stages. The Linux machine needs Python 3.12 with [OpenVINO](../config/direct-requirements.txt) and the controller needs normal SSH aliases for the two private peers. The Windows worker uses its existing `py/python.exe` environment. Both machines expect the worker root `~/intel-decode-bench`, verified `rt/` from `scripts/stage.py runtime`, `config/` and the benchmark scripts in `scripts/`.

On Linux, point CASCADIA at a full [Cascadia checkout](https://github.com/labscommunity/cascadia/tree/4f02d54fc7cea511060d3369251f921b022d2115). Choose a fresh session name on both machines. For a fresh root with no external model cache, the example below creates all seven stage trees. If `scripts/stage.py` finds a matching pre-existing directory under `~/models`, use that verified path for the corresponding export.

~~~sh
cd ~/intel-decode-bench
session=split-study
mkdir "$session"
cp scripts/shard_worker.py scripts/shard_manifest.py "$session/"
cp -R config scripts "$session/"
cd "$session"
py=../ov/bin/python
rev=4f02d54fc7cea511060d3369251f921b022d2115
git -C "$CASCADIA" archive "$rev" tools/gemma4_surgery/export_gemma4_text.py tools/qwen36_surgery/export_qwen36_moe.py | tar -xf -
"$py" scripts/stage.py gemma12 qwen14 oss20 qwen27 qwen30 qwen35
"$py" scripts/shard_extra.py models/llama70
"$py" scripts/check_sink.py models/gpt-oss-20b-int4-ov
patch -o tools/gemma4_surgery/gemma12.py tools/gemma4_surgery/export_gemma4_text.py <scripts/gemma12-unified.patch
"$py" tools/gemma4_surgery/gemma12.py --model models/gemma-4-12B-it-int4-ov --output-dir gemma12-r2 --skip-tokenizer-regen --total 2
"$py" tools/qwen36_surgery/export_qwen36_moe.py --model models/Qwen3.6-27B-int4-ov --out qwen27 --total 2
"$py" tools/qwen36_surgery/export_qwen36_moe.py --model models/Qwen3.6-35B-A3B-int4-ov --out qwen35 --total 2
"$py" scripts/shard_export.py models/Qwen3-14B-int4-ov qwen14 --tools tools
"$py" scripts/shard_export.py models/gpt-oss-20b-int4-ov oss20 --tools tools
"$py" scripts/shard_export.py models/Qwen3-30B-A3B-Instruct-2507-int4-ov qwen30 --tools tools
"$py" scripts/shard_export.py models/llama70 llama70 --tools tools
~~~

For matched one-PC controls, also generate the following four single-stage directories on Linux. The two Qwen3.6 controls reuse the paired exports.

~~~sh
"$py" scripts/shard_export.py models/gemma-4-12B-it-int4-ov gemma12-one --tools tools --whole --gemma-unified
"$py" scripts/shard_export.py models/Qwen3-14B-int4-ov qwen14-one --tools tools --whole
"$py" scripts/shard_export.py models/gpt-oss-20b-int4-ov oss20-one --tools tools --whole
"$py" scripts/shard_export.py models/Qwen3-30B-A3B-Instruct-2507-int4-ov qwen30-one --tools tools --whole
python3 shard_manifest.py gemma12-one qwen14-one oss20-one qwen27 qwen30-one qwen35 >head-local.jsonl
~~~

Copy the session’s `shard_worker.py`, `shard_manifest.py` and each model tree under the corresponding session folder on Windows. Omit the large first-stage XML and BIN files on Windows. Keep the common metadata, tokenizer and second stage. Do not overwrite any existing model directory. From the session folders run `python shard_manifest.py gemma12-r2 qwen14 oss20 qwen27 qwen30 qwen35 llama70` on Linux and the same command with `--tail-only` on Windows. Save each stdout as a separate JSONL file. Compare the tail’s files with the source before timing. A head file digest mismatch is grounds to investigate the copy.

On the controller set PTL1 and PTL2 to configured SSH aliases whose HostName values are their Tailscale IPv4 addresses. Run a single model at a time.

~~~sh
python3 scripts/shard_pair.py qwen30 --tree qwen30 --session split-study --ptl1 "$PTL1" --ptl2 "$PTL2" --direct
~~~

For Gemma, use `gemma12 --tree gemma12-r2`. Omit `--direct` for the relay control only. Run `python3 scripts/shard_import.py --head head.jsonl --tail tail.jsonl .work/sharded/<capture>` in a separate working copy for a new study. Import refuses to overwrite prior captures. On PTL 1, select the one-PC control with `python3 scripts/shard_pair.py qwen30 --tree qwen30-one --session split-study --ptl1 "$PTL1" --single`. For 27B and 35B, use `qwen27` or `qwen35` as both the model key and tree. For the other three use the corresponding `-one` tree. Import one-PC trials with `--head head-local.jsonl` and no tail argument. The ordinary build never starts a worker.

For Qwen3 14B, repeat each layout with `--chat` and its original tree. This loads the [chat-formatted prompts](../workloads/qwen14-chat.json). The importer records the two runs separately. The verifier requires identical stage digests between the two template choices on a given layout.

## Checking historical measurements

The [archive extractor](../scripts/shard_archive.py) reads immutable Git objects from two sibling checkouts. Use `python3 scripts/shard_archive.py --check --repos /path/to/parent` if both are present. Normal verification uses only the included timing summaries.

- [Cascadia ECG](https://github.com/labscommunity/cascadia-ecg-bench/tree/b1a610596b2a57aa3e58982e64b789169e054f7f). The extractor selects completed medium prompts at 975 in and 256 out, thinking off. It checks the layer ranges in the rank logs. The earlier harness subtracted time to first token from a separate probe. We verify each rounded rate against 255 divided by that adjusted elapsed time, then take the median of the recorded rates. The 35B runs are B5, C1 and C2 on one, two and three Windows machines. The 122B records are D4k with a 2 ms keep-alive and K9 with it off. The keep-alive is specific to the earlier branch. See the [study’s build notes](https://github.com/labscommunity/cascadia-ecg-bench/blob/b1a610596b2a57aa3e58982e64b789169e054f7f/results/E2E-clean-branch.md).
- [Inkling](https://github.com/labscommunity/cascadia-inkling-panther-lake-paper/tree/6493ed8d917d195b36589811d7322855ddf17bdb). Two mixed phases per load at 1, 8 and 88 streams, 23–48 prompt tokens across the selected loads and 128 generated tokens. Within each cohort, count tokens after the latest first token through the earliest final token. Within each phase, divide summed counts by summed durations. Report the arithmetic mean of the two phase rates. The extractor checks the result against the original study’s curve. It preserves sample counts, time windows, paths and source digests without copying original prompt text.
