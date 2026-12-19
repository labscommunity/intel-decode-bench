# Using the benchmark data

For a quick answer, open the [one-page comparison](../report/intel-decode.pdf). For a particular workload, open the [calculator](../report/capacity.html) locally or filter [capacity.csv](../derived/capacity.csv) by `key`, `device`, `gpu` and `streams`. All rates use generated tokens per second.

## Budget and sharding exports

- [Hardware costs](../derived/hardware-costs.csv) price one fleet per row. Filter to `track=primary`, `streams_per_device=8`, `throughput_retained_pct=100` and PTL 1 for the handout. A negative `savings_usd` or `savings_pct` is a premium. The higher-load series has its own eight-stream control. See the [price sources and formulas](COSTS_AND_SHARDING.md).
- [Sharding](../derived/sharding.csv) describes placements of one copy. Filter `series=Lab` for two-PC peer runs or `series=One PC` for the matched single-machine runs. The [placement comparison](../derived/placement-comparison.csv) joins them by model. Negative changes mean the two-PC layout decoded more slowly. The `identical_responses` field counts exact matches between decoded texts for the same five prompts. The `same_text_*` columns recompute medians and their percentage difference on just the matched prompts. All five trials remain in the main comparison. The relay and Qwen3 14B chat controls and two earlier studies have their own series labels. Layer counts run from the input stage to the output stage. Each layout includes a separate purchase estimate using the price for the measured RAM capacity. Streams count simultaneous replies for that layout.
- [Sharding trials](../derived/sharding-trials.csv) preserve the five timed requests per placement or relay capture. Each first and last timestamp is measured in microseconds from the same request cohort origin. Use the logged engine token count when the API reports zero. See the [protocol](SHARDING_PROTOCOL.md).
- The [handout ZIP](../report/cascadia-brief.zip) contains the one-pager, two editable slides with speaker notes, a PDF of the slides, the offline calculator, device matrix, methods and aggregate CSVs. Extract the archive and open `index.html`. Its local links do not depend on a deployment.

## Machine names

| Test PC | Short name | OS | Device ID in the archive | ID in the site preview |
| --- | --- | --- | --- | --- |
| Panther Lake Machine 1 | PTL 1 | Ubuntu | `alpha` | `panther-lake-1` |
| Panther Lake Machine 2 | PTL 2 | Windows 11 | `beta` | `panther-lake-2` |

Use the `machine` column to read the Intel CSVs. For joins, keep using the original `device`, `pc` and `run` fields. In the paired files, `alpha_tps` and `isolated_alpha` refer to PTL 1, and `beta_tps` and `isolated_beta` refer to PTL 2.

## Read one comparison

For `qwen30`, PTL 1 (`alpha`), `H100 SXM 80GB` and `8`, the two unrounded medians give a ratio of 9.06. A fleet of nine at the measured median supplies 923.48 tokens/s, just below 929.80. Ten could supply 1,026.08 tokens/s if fully utilized. The fleet must retain 90.62% of this sum to reach the H100. The calculator can vary that assumption.

This estimate gives eight streams to the GPU and **eight to each PC**. That means 80 requests on ten PCs. For only eight requests in all, even the fastest tested split would provide just 264.46 tokens/s. At one stream the two measured rates are 33.06 and 217.62. A count of seven at one stream describes the summed capacity to handle seven different answers. It cannot accelerate any one answer.

### How much simultaneous work would fill the gap?

Eighty requests would keep all ten PCs at the eight-stream load. A mix of lighter and heavier loads can reach the GPU target with fewer requests under ideal conditions. For this example we hold the number of PTL 1 replicas fixed, restrict each PC to the measured 1, 2, 4 or 8 streams, and add the medians without routing loss. The [calculation](../tests/test_reference.py) checks every distinct allocation on those hosts.

| Qwen3 30B target at eight streams | PTL 1 replicas | Fewest simultaneous requests on this grid | Allocation | Projected tok/s | Best with fewer requests |
| --- | ---: | ---: | --- | ---: | ---: |
| H100 SXM, 929.80 tok/s | 10 | 70 | Eight PCs at 8, one at 4 and one at 2 | 938.79 | 927.96 |
| GH200, 1,052.17 tok/s | 11 | 80 | Nine PCs at 8 and two at 4 | 1,063.27 | 1,041.40 |

For the H100 comparison the 70-request mix has less than 1% headroom. Losing 1% of that sum drops it below the target. These are illustrative projections. Untested loads, uneven response lengths, arrival timing and scheduling overhead can change the result. The PDF compares the same load per device throughout.

## Find the right table

All tables below are in [derived](../derived). Keep independent experiments separate when filtering.

| Question | Files | Unit of observation |
| --- | --- | --- |
| What did each device deliver? | [summary.csv](../derived/summary.csv), [reference.csv](../derived/reference.csv) | One Intel PC or NVIDIA GPU at one measured load |
| How many identical PCs would match? | [capacity.csv](../derived/capacity.csv) | One PC and one GPU running the same workload at the same load per device |
| How much did repeats vary? | [cohorts.csv](../derived/cohorts.csv), [reference-cohorts.csv](../derived/reference-cohorts.csv) | One synchronized batch. Exclude `repeat = -1` for a timed result |
| What happened when the PCs ran simultaneously? | [paired.csv](../derived/paired.csv), [paired-cohorts.csv](../derived/paired-cohorts.csv) | One Linux and one Windows PC, equal streams per PC, measured together |
| What if both devices run a larger scheduler? | [load-pcs.csv](../derived/load-pcs.csv), [load-study.csv](../derived/load-study.csv), [load-matched.csv](../derived/load-matched.csv) | Larger scheduler at 8, 16, 32 or 64 streams per device |
| What if each PC stays at eight while GPU load rises? | [load-scenarios.csv](../derived/load-scenarios.csv) | One large GPU load against one original PC curve. Fixed-demand columns allow each PC 1, 2, 4 or 8 streams |
| Does the serving interface matter? | [engine-control.csv](../derived/engine-control.csv), [engine-capacity.csv](../derived/engine-capacity.csv) | Direct OpenVINO on the same Qwen3 30B export |
| Does the input template matter? | [chat-control.csv](../derived/chat-control.csv), [chat-capacity.csv](../derived/chat-capacity.csv) | Qwen3 14B with the one-turn template and thinking disabled |
| Were there pauses or unusual outputs? | [token-gaps.csv](../derived/token-gaps.csv), [output-checks.csv](../derived/output-checks.csv) | Gaps between tokens within individual responses, plus text diagnostics for each run |
| How much did the Windows GPU allowance matter? | [memory-control.csv](../derived/memory-control.csv) | Each row pairs 57% and 85% on the same system, model and concurrency |
| Which measurements are already public? | [publications.csv](publications.csv) | One verified curve with four live result URLs and a digest of the submitted JSON |
| How large is the study? | [volume.csv](../derived/volume.csv) | One verified curve. Sum timed requests here to count the study once |

## Windows GPU memory check

The 35B row in the main comparison comes from `beta-qwen35-ov-commit85`. The original [57% capture](../raw/memory-control/beta-qwen35-ov) remains intact. For 30B, we keep the original 57% primary so the two-PC and single-PC comparisons use the same setting. We keep the 85% repeat separate. Each workload has one primary observation and one comparison observation at each load. Account for each only once via the volume table.

The memory table reports the median, minimum and maximum of five cohort rates, the median time to first token, and the distribution of consecutive token gaps within each stream. `speedup` divides the unrounded 85% median by the 57% median. `identical_completions` counts the paired outputs with the same text hash and, when available, the same generated token IDs. The comparison matches each request by load, repetition and prompt index. Both settings use the same 1 GB KV cache. See the [memory observations](HOSTS.md#windows-gpu-memory-and-qwen36-35b) for probe limitations.

## Field definitions

- `source` and `source_revision` identify the common model and the tokenizer reference used to build the [workload packet](../workloads). `artifact_repo` and `revision` identify the actual files on each host. Pair the revision with that repository when downloading. Conversion dates can differ. `weights` names the format. NVIDIA rows also give the resolved `activation_dtype`.
- `prompt_sha256` and `input_ids_sha256` identify the prompt bank and token sequences. The chat and paired studies use different banks. Within each comparison, input IDs and requested lengths match.
- `run` identifies a capture. `pc_run` and `reference_run` link a projection to its two captures. Use the run ID when joining. The primary and load-study schedulers each include an independent eight-stream point.
- `decode_tps` is the median aggregate rate in the time interval shared by all requests. `per_stream_share` divides this by concurrency. It is an average share. `wall_tps` includes prompt processing and completion of the slowest stream.
- `median_ttft_ms` and `p95_ttft_ms` summarize time to first token across individual timed requests. `cv_pct` uses sample standard deviation divided by the mean of the five aggregate rates. The observed extremes are `min_tps` and `max_tps`.
- `raw_ratio` divides unrounded GPU and PC medians. `replicas` rounds that ratio up. `total_requests` multiplies this count by streams per PC. `ideal_fleet_tps` is the sum of those medians. `required_fraction` is the fraction needed to match the GPU.
- `low` divides the slowest GPU repeat by the fastest PC repeat and rounds up. `high` reverses the extremes. These bounds describe sensitivity to the runs observed. They have no statistical coverage guarantee.
- `fixed_demand_pcs` is empty if no split of the same number of active requests among PCs matches the GPU. In that case, `fixed_demand_tps` and `fixed_allocation` show the best achievable sum using tested loads. Otherwise they describe a split using the fewest PCs.
- In the paired table, `projected` sums isolated medians for the two different hosts. `ratio` divides the simultaneous median by that sum. In a paired cohort, `min_overlap` is the smallest fraction of post-first tokens from any request inside the common window.

## Reproduce a point

Each accepted capture stores settings in `run.json`, the exact inputs in `prompts.json`, and timestamped evidence in `trace.jsonl`. Paired runs keep the two worker logs and configurations in the corresponding subdirectories. The PC and GPU manifests and [protocol](PROTOCOL.md) describe the file checks and device preflight.

Within a cohort, take the maximum first-token timestamp and minimum final-token timestamp across streams. Count all events strictly after that start and through that end. Divide the count by the window length in seconds. Use the median of the five full repetitions at each load. The [independent audit](../scripts/audit.py) does this from the raw microsecond arrays with exact rational arithmetic and checks counts, demand limits and two-PC sums. Warm-ups, [failed attempts](EXCLUSIONS.md) and pilots have no weight in a reported estimate.
