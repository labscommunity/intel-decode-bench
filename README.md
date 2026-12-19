# Cascadia on Panther Lake · throughput, hardware cost and sharding

[One-page PDF](report/intel-decode.pdf) · [Two slides](report/panther-lake-slides.pdf) · [PowerPoint](report/panther-lake-slides.pptx) · [Offline calculator](report/capacity.html) · [Handout ZIP](report/cascadia-brief.zip) · [Full device matrix](report/device-matrix.pdf) · [Draft reply to Abdullah](docs/REPLY.md)

**For Qwen3 30B at eight streams per device, ten PCs project to $17,000, saving $8,000 (32%) against the supplied $25,000 H100 price.** Each PC costs an assumed $1,700. This fleet serves 80 independent requests against eight on the H100. The price comparison covers equipment only. At 64 streams per device in the separate load test the estimate rises to 18 PCs and $30,600.

**Sharding answers a different question.** One 32 GB PC can serve any of the six primary models. We also measured individual replies on two PCs sharing one model. See [the split measurements](#one-model-across-multiple-pcs), [estimated hardware costs](derived/hardware-costs.csv) and the [price sources and limitations](docs/COSTS_AND_SHARDING.md).

| Test PC | Short name | Operating system |
| --- | --- | --- |
| Panther Lake Machine 1 | **PTL 1** | Ubuntu 26.04.1 LTS |
| Panther Lake Machine 2 | **PTL 2** | Windows 11 Pro for Workstations |

Both PCs use a Core Ultra X7 358H, Arc B390 graphics and 32 GB of DDR5-4800. Each machine has its own measurements.

We estimate that **10 Panther Lake PCs** can match the aggregate decode throughput of one H100 SXM on Qwen3 30B-A3B Instruct 2507 at eight streams per device. The GPU decoded 929.80 tokens/s. PTL 1 delivered 102.61 tokens/s. The ratio of the unrounded medians is 9.06. Rounding up gives 10 fully busy replicas serving 80 independent requests. Across the five observed repeats the estimate ranges from 9 to 10. Ten deliver a projected 1,026.08 tokens/s. They must sustain at least 90.62% of that sum to reach the H100 rate.

With **only eight requests total**, splitting them across eight PTL 1 replicas projects to at most 264.46 tokens/s at the tested loads. For **one answer**, the H100 generated 217.62 tokens/s and PTL 1 delivered 33.06 tokens/s. Adding independent replicas does not shorten that answer. Across the six models, the best split of only eight requests among PTL 1 replicas reached 8.3% to 28.4% of the corresponding eight-stream H100 rate.

[All systems and ranges](derived/capacity.csv) · [Site upload guide](intelinside/README.md) · [Site preview ZIP](intelinside/website.zip) · [Primary results ZIP](intelinside/primary-results.zip)

![Projected replicas of Panther Lake Machine 1 (Ubuntu) per H100 at eight requests per device, ranging from ten for Qwen3 30B to twenty-four for gpt-oss-20b. The last column compares one reply.](report/pcs-per-h100.svg)

**Published measurements.** [60 verified results](docs/publications.csv) are live on intelinside.ai. The [remaining 15 curves](intelinside/pending-results.zip) depend on [catalog PR 164](https://github.com/labscommunity/intelinside/pull/164) and site catalog sync. The full website preview remains private.

**We tested two PCs together.** On Qwen3 30B with eight streams each, PTL 1 and PTL 2 delivered 197.89 tokens/s together, 99.1% of their summed standalone medians. With only eight requests total they delivered 135.69 tokens/s. [The physical test](#two-pcs-serving-together) covers two machines. Larger fleet counts are projections.

## Equipment cost at eight streams per device

Five of the six PTL 1 projections fall below $25,000 at full throughput. At 90% retention, four do. The 20B model is the largest premium at either setting. The [calculator](report/capacity.html) accepts equipment prices and a retention percentage. The [parts list](docs/COSTS_AND_SHARDING.md#equipment-budget) prices a 32 GB PC against the accelerator alone and excludes networking, operating expenses, the H100 server and support.

## Panther Lake Machine 1 on Ubuntu

The six rows use the same checkpoint families and exact input IDs. All rates are median decode tokens/s. Concurrent rates sum all eight streams on one device. Both PC-count columns assume eight independent requests per device.

| Model | PTL 1 · 1 stream | H100 · 1 | GH200 · 1 | PTL 1 · 8 streams | H100 · 8 | GH200 · 8 | PCs per H100 | PCs per GH200 | Fleet cost | vs. $25k H100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 12B IT | 8.62 | 95.87 | 107.50 | 60.16 | 724.00 | 817.25 | 13 | 14 | $22,100 | $2,900 less |
| Qwen3 14B | 7.15 | 89.21 | 105.31 | 53.69 | 689.97 | 814.76 | 13 | 16 | $22,100 | $2,900 less |
| gpt-oss-20b | 24.16 | 303.73 | 313.44 | 72.25 | 1,674.97 | 1,739.24 | 24 | 25 | $40,800 | $15,800 more |
| Qwen3.6 27B | 4.60 | 51.45 | 61.46 | 33.28 | 386.57 | 458.13 | 12 | 14 | $20,400 | $4,600 less |
| Qwen3 30B-A3B Instruct 2507 | 33.06 | 217.62 | 233.72 | 102.61 | 929.80 | 1,052.17 | 10 | 11 | $17,000 | $8,000 less |
| Qwen3.6 35B-A3B | 30.78 | 259.11 | 284.07 | 110.68 | 1,123.10 | 1,247.30 | 11 | 12 | $18,700 | $6,300 less |

The headline model was available on both Panther Lake hosts before testing. The estimates vary substantially with architecture, batch size, OS, runtime and weights. See the [device matrix](report/device-matrix.pdf) for PTL 2, Lunar Lake and the other GPUs. Each device has its own result. We do not average the machines or generalize a single host to its entire generation.

## One model across multiple PCs

Each machine runs consecutive layers. The [sharding table](derived/sharding.csv) records the number of machines, RAM, layers, throughput and price of each working configuration. A pair of 32 GB PCs costs $3,400 in this scenario. The pair serves one copy. Its measured rate does not establish H100 parity.

![Single-response throughput on PTL 1 alone and across PTL 1 and PTL 2 using Cascadia and OpenVINO. The historical 122B and 975B studies use different configurations.](report/sharding.svg)

[Matched one-PC controls and split rates](derived/placement-comparison.csv) · [Five-trial results](derived/sharding-trials.csv) · [Raw records](raw/sharding) · [How to repeat](docs/SHARDING_PROTOCOL.md) · [What fits](docs/COSTS_AND_SHARDING.md#what-fits-and-what-was-measured)

We retested the models that fit using the same Cascadia engine, prompts and streaming client on both layouts. These single-PC controls use a different serving path from the independent-copy price table.

| One response · Cascadia and OpenVINO | 32 GB PCs needed to fit | Layers per stage | PTL 1 alone (tok/s) | Across 2 PCs (tok/s) | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 12B IT | 1 | 24/24 | 8.80 | 7.63 | -13.3% |
| Qwen3 14B | 1 | 20/20 | 6.99 | 4.48 | -35.8% |
| gpt-oss-20b | 1 | 12/12 | 18.08 | 12.54 | -30.6% |
| Qwen3.6 27B | 1 | 32/32 | 4.12 | 3.92 | -4.9% |
| Qwen3 30B-A3B Instruct 2507 | 1 | 24/24 | 29.78 | 20.94 | -29.7% |
| Qwen3.6 35B-A3B | 1 | 20/20 | 22.79 | 14.69 | -35.5% |
| Llama 3.3 70B Instruct | 2 | 40/40 | Doesn’t fit | 1.76 | — |

Splitting slowed a single reply on all six models that fit on one PC. On Qwen3 30B, one reply ran 29.7% slower across both machines. With separate complete copies, the same two physical PCs processed 16 independent replies at 197.89 tok/s in aggregate. The 70B weights occupied 37.7 GB before runtime buffers, so two 32 GB PCs were necessary for this resident layout.

The 14B plain prompts produced numeric lists. With its chat template, the model produced prose at 7.15 tok/s on PTL 1 and 4.69 on the pair. Across the six main tests, 28 of 30 replies matched exactly between layouts. The [two differing gpt-oss-20b responses](docs/SHARDING_PROTOCOL.md#sensitivity-to-generated-text) left the rounded slowdown unchanged. See the [output checks](derived/sharding-output-checks.csv). We did not grade response quality.

The separate Windows study measured 10.54 tok/s on Qwen3.5 122B across three 32 GB PCs ($5,100) with a 2 ms GPU keep-alive. The earlier Inkling study used eleven 64 GB machines ($25,300 using a separate $2,300 budget) and reported 7.96 tok/s at one stream and 60.29 at 88. Those tests used different protocols. There is no paired H100 run for 70B, 122B or 975B.

## Panther Lake Machine 2 on Windows 11

**Raising the Windows GPU memory budget largely resolved the 35B slowdown on PTL 2.** We raised the setting from 57% to 85% and restarted the idle PC. The measured budget grew from 17.23 to 26.06 GiB. With the same OpenVINO INT4 model, prompts and cache size, single-stream decode rose from 1.40 to **25.16 tok/s**. At eight streams it rose from 10.89 to **103.71 tok/s**, projecting to **11 PTL 2 replicas per H100** instead of 104. The eight-stream estimate needs 88 simultaneous requests across the PCs and 98.45% of their summed rates. PTL 1 reached 110.68 tok/s with eight streams.

Only the 35B primary result on PTL 2 uses 85%. In a separate control, Qwen3 30B on PTL 2 delivered 97.11 tok/s at 57% and 95.29 at 85% with eight streams. See [all four loads](derived/memory-control.csv) and [the memory diagnostics](docs/HOSTS.md#windows-gpu-memory-and-qwen36-35b). We did not isolate the restart or directly measure individual memory evictions.

## Other NVIDIA deployments

At eight streams each, the **GH200 96 GB** produced 1,052.17 tokens/s on Qwen3 30B. Matching that rate would take 11 fully loaded PTL 1 replicas with 88 simultaneous requests. The GH200 delivered 233.72 tokens/s to a single response. Across the six releases this GH200 guest was 3.8% to 18.5% faster than the H100 at eight streams. [The selection notes](docs/RESEARCH.md#which-instance-to-use-for-a-repeat) cover the host differences and the next Blackwell comparison.

The older **Quadro RTX 6000 24 GB** was tested only on Qwen3 14B, using the official AWQ INT4 release and FP16 activations. It reached 50.19 tokens/s at one stream and 284.02 at eight. Matching the latter projects to six PTL 1 replicas serving 48 requests. The H100 and GH200 each ran the larger BF16 weights for this model. Their measured eight-stream rates of 689.97 and 814.76 tokens/s project to 13 and 16 PTL 1 replicas respectively.

The PCs run compressed OpenVINO INT4 releases. Cascadia uses the local streaming API. The standalone Gemma and Qwen3.6 releases have separate language and embedding graphs and use direct OpenVINO GenAI. The distributed runs all use Cascadia. H100 and GH200 run the corresponding source releases through vLLM on CUDA with BF16 weights or, for gpt-oss-20b, MXFP4 expert weights. We checked tokenizer equivalence for all 48 primary prompts and replayed the exact token ID arrays on NVIDIA. Precision and timing boundaries can affect the comparison. No quality, cost or power equivalence is implied. B200 was unavailable. Lambda’s single-GPU list did not include GB300. The study makes no estimate for either. See [model and hardware selection](docs/RESEARCH.md).

## What changes at 64 streams?

With 64 active requests per device on the larger scheduler, the GPU and PC curves separate further. The last two columns use the same ceiling rule as the primary test.

| Model | PTL 1 tok/s | H100 tok/s | GH200 tok/s | PCs per H100 | PCs per GH200 | Fleet cost | vs. $25k H100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 14B | 263.84 | 4,533.38 | 5,289.09 | 18 | 21 |
| Qwen3 30B-A3B Instruct 2507 | 259.47 | 4,483.23 | 5,166.82 | 18 | 20 |

For Qwen3 30B, these counts require 1,152 and 1,280 simultaneous PC requests respectively. With only 64 requests across the entire fleet and the primary one-to-eight-stream PC settings, the best ideal split projects to 2,115.71 tokens/s. We saw higher throughput at 64 streams than at 8. We did not establish a peak. See the [matched results](derived/load-matched.csv) and the [separate fixed-demand projections](derived/load-scenarios.csv).

## Two PCs serving together

One client sent distinct prompts to PTL 1 and PTL 2 over the local network and timed both hosts with one clock. Rates are median decode tokens/s. The last column compares the measured 16-request batch with the sum of the two standalone eight-stream medians. Values slightly over 100% can reflect run-to-run variation.

| Model | 4 per PC, 8 total | 8 per PC, 16 total | Sum at 8 per PC | Measured / sum |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 14B | 55.88 | 108.04 | 107.34 | 100.7% |
| gpt-oss-20b | 89.01 | 139.61 | 138.24 | 101.0% |
| Qwen3 30B-A3B Instruct 2507 | 135.69 | 197.89 | 199.71 | 99.1% |

For gpt-oss, two short warm-ups and one later measured attempt failed the overlap requirement. The predeclared confirmation passed with the same scoring rule. The [excluded attempts](docs/EXCLUSIONS.md) remain available. These failures matter when planning for variability.

See the [paired medians](derived/paired.csv) and [all paired cohorts](derived/paired-cohorts.csv) for the four loads. These physical tests cover one Linux PC and one Windows PC. They cannot establish how efficiently ten identical machines would share traffic.

## Evidence and tools

The [data guide](docs/DATA.md) explains the tables, units and calculations. Its [mixed-load example](docs/DATA.md#how-much-simultaneous-work-would-fill-the-gap) shows why ten PTL 1 replicas at 70 simultaneous requests could just reach the H100 target under ideal conditions. A 1% loss from that sum would erase the margin.

- Download [the calculator](report/capacity.html) as a raw file and open it locally. It works offline. Choose a measured GPU or a custom target. Adjust the fraction of throughput retained to allow for routing overhead. For example, Qwen3 30B at 90% of the summed PTL 1 rates requires 11 PCs to match the eight-stream H100 measurement. This scenario is separate from the measured two-PC result.
- [Intel medians](derived/summary.csv), [NVIDIA medians](derived/reference.csv) and [capacity estimates](derived/capacity.csv) cover 1, 2, 4 and 8 streams. The capacity table includes unrounded ratios, observed sensitivity, simultaneous requests needed and the fixed-demand calculation.
- The [standalone and replica inventory](derived/volume.csv) counts 2,250 primary requests, 4,125 single-device control requests and 450 paired requests. Together these produced 1,747,200 output tokens in 6,825 timed requests. Calibration, warm-ups and failed attempts are excluded. Separately, [the sharding study](derived/sharding-trials.csv) adds 35 timed peer requests, 30 matching one-PC controls, five relay controls and ten chat-template checks. The 80 new timed requests produced 20,480 additional output tokens. Earlier published studies are outside both counts.
- [Intel cohorts](derived/cohorts.csv) and [NVIDIA cohorts](derived/reference-cohorts.csv) include warm-ups. [Raw evidence](raw) contains engine settings, original timings and outputs. [Workload packets](workloads) hold the prompts and checked input IDs.
- [Direct engine control](derived/engine-control.csv) times the same Qwen3 30B export on PTL 1 through OpenVINO GenAI. At eight streams it delivered 103.39 tokens/s, up 0.76% from the Cascadia API result. This puts the ratio at 8.993 and the rounded estimate at [nine PCs](derived/engine-capacity.csv). Nine such replicas would have less than 0.1% nominal headroom. Use ten for the streamed comparison.
- [Prompt controls](derived/chat-control.csv) and [output checks](derived/output-checks.csv) track Qwen3 14B's tendency to continue the numbered list with numbers alone. With the official one-turn chat template, every response contained words. At eight streams PTL 1 delivered 54.69 tokens/s and the H100 delivered 689.35. Both prompt formats project to [13 PTL 1 replicas](derived/chat-capacity.csv) for H100. Under chat, GH200 reached 815.04 tokens/s across eight and the estimate moved from 16 to 15 PTL 1 replicas. Quadro reached 282.91 and still projects to six PCs.
- [Model selection](docs/RESEARCH.md), [protocol](docs/PROTOCOL.md), [CUDA replay](docs/REFERENCE.md), [host checks](docs/HOSTS.md) and [excluded attempts](docs/EXCLUSIONS.md) explain conditions and limits.
- [Sharing results](intelinside/README.md) covers private previews, individual measurements, the four missing catalog entries and the optional website package. The build does not publish.

## Reading the study

**Holding the request count fixed changes the answer.** Across all 148 primary comparisons, no allocation of the same total number of active requests reached the corresponding GPU rate. The [fixed-request columns](derived/capacity.csv) cover 37 matches of a model, PC and GPU at four loads each. We checked every partition into groups of 1, 2, 4 or 8 requests. This is an upper estimate for independent replicas using these measured loads. The [model sharding experiment](#one-model-across-multiple-pcs) has a separate table.

Divide a target's median decode tokens per second by the matching device median and round up. Use the same model release, prompt tokens, output length, timing rule and number of streams **per device**. Count one complete PC per independent replica. A projection of five devices at eight streams each assumes 40 active requests. Holding the queue to eight requests is a different constraint. The calculator handles both cases.

Extra replicas cannot accelerate a single answer. Eight streams is a load point. It does not establish peak GPU capacity. The primary study uses warm models, 512-token English prompts, 256 generated tokens, greedy decoding and five timed cohorts at each of 1, 2, 4 and 8 streams. All primary Intel measurements run on one GPU through Cascadia or the OpenVINO GenAI step API. The PDF labels each path.

## Rebuild offline

Use Python 3.12 from the repository root. Once the rendering dependencies are installed, these commands need no network or device access.

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r config/report-requirements.txt
.venv/bin/python scripts/verify.py
~~~

The verifier checks the committed SHA-256 digests, rebuilds in a temporary directory and reruns the test suite without modifying the checkout. A separate [audit](scripts/audit.py) checks both the physical pair and each fixed-demand allocation. It uses binary search on raw event times and exact rational arithmetic to check the medians, rounded counts and ranges. It can also run alone with `python3 scripts/audit.py` using only the standard library. Use `.venv/bin/python scripts/build.py` to regenerate files after a new import.

To check both upload formats, pass local copies of the [site file schema](https://github.com/labscommunity/intelinside/blob/main/results/schema.json) and [OpenAPI document](https://www.intelinside.ai/api/openapi.json) as `--file-schema` and `--openapi`. The command validates the actual curves and example request structures offline. The placeholder numeric rig ID stays in memory. To prepare a local set of eligible primary results for review, use `python3 scripts/intelinside.py --catalog --stage-ready .work/ready`. The only network action reads the live catalog.

For an optional browser test, use Node with Playwright 1.63.0 and Chromium. Run `node tests/browser.cjs` from this directory. If the browser is installed separately, set `CHROME` to its executable path. The test uses `python3` for the CSV and ZIP inputs. It checks costs, sensitivity, invalid inputs and the sharding tables. It compares every workload and four planning assumptions per point against the rendered private calculator and the HTML inside the site package with networking disabled. It checks three screen widths.

## Run on a benchmark machine

Use a clean host-specific folder containing just `config/` and `scripts/`. The committed `raw/` tree is the evidence archive. The runners refuse to overwrite a prior run. The examples use PTL 1 (Ubuntu) and its runner key `alpha`. Check that the machine is idle before testing.

~~~sh
python3 scripts/stage.py runtime
python3 scripts/run.py alpha qwen14 --download
python3 scripts/run.py alpha oss20 --download
python3 scripts/run.py alpha qwen30 --download
~~~

For PTL 2 (Windows 11), use the local Python executable and the runner key `beta`. For standalone exports with separate embedding graphs, install the pinned OpenVINO packages in a dedicated Python 3.12 environment on the worker and run these commands.

~~~sh
python3 -m venv ov
ov/bin/python -m pip install -r config/direct-requirements.txt
ov/bin/python scripts/direct.py alpha gemma12 --download
ov/bin/python scripts/direct.py alpha qwen27 --download
ov/bin/python scripts/direct.py alpha qwen35 --download
~~~

Use the corresponding Python executable on Windows. See [the memory protocol](docs/PROTOCOL.md#windows-memory-comparison) for the 85% retests. Only one worker runs at a time. The manifest pins SHA-256 checksums for large files and Git object hashes for small files. Previously staged matching directories are reused. The launcher checks for conflicting workers, low host memory and a `PAUSE` file. GPU allocation limits can still prevent a run. There is no automatic CPU fallback. See [host checks](docs/HOSTS.md) for the additional conditions on the shared Lunar Lake system. That unit requires `config/guard-requirements.txt` and the idle guard in `scripts/run.py`. Capture the entire console log there. A guard stop ends the queue.

Copy the finished host directory, including `worker.log`, `run.json`, `prompts.json` and `trace.jsonl`, into a separate staging area on the controller. Import with `python3 scripts/import_run.py STAGING/alpha-qwen14` using the actual path. For Lunar Lake supply `--guard-log STAGING/controller.log` as well. Analysis rejects short completions, incomplete cohorts, inconsistent flags, model or prompt mismatches and duplicate primary measurements. Preserve a failed run separately for diagnosis. Rebuild after each successful import.

The [workload generator](scripts/workloads.py) is optional. Regeneration requires `config/workload-requirements.txt` and internet access for the pinned public tokenizer files. The CPU tokenizer check generates no throughput scores. Model weights, executables, cloud credentials and downloaded runtimes are excluded from Git.
