# Hardware cost and model sharding

[One-page handout](../report/intel-decode.pdf) · [Editable slides](../report/panther-lake-slides.pptx) · [Offline calculator](../report/capacity.html) · [Cost rows](../derived/hardware-costs.csv) · [Sharded rates](../derived/sharding.csv)

## Which number to use

- For a queue of independent requests, each PC can hold a complete copy of a smaller model. Divide one H100’s measured throughput by one PC’s rate at the chosen load and round up. The result is an estimated **number of copies**.
- To serve a model larger than one machine can hold, Cascadia can divide the decoder layers across machines. Each token passes through all stages. The result is a **measured configuration for one copy**. The machines in a pipeline share a single response.
- To estimate latency for one user, use the one-stream rate and account separately for prompt processing. Throughput with more users cannot predict the latency of that one response.

## Equipment budget

The scenario uses **$25,000 for one H100 SXM 80 GB accelerator** as requested. The benchmark measured one GPU in a server. The price excludes its host. We had no invoice for a Panther Lake PC, so we used a parts estimate for a working 32 GB machine. These are US dollar planning inputs recorded December 19, 2026.

| Component | Example price | Evidence |
| --- | ---: | --- |
| ASRock Industrial NUC BOX-358H, X7 358H, Arc B390, barebone | $1,038.99 | [Newegg product](https://www.newegg.com/asrock-industrial-fanned-embedded-box-intel-core-ultra-x7-358h-nuc-box-358h/p/N82E16856179018) |
| Crucial CT2K16G48C40S5, 2 × 16 GB DDR5-4800 SO-DIMMs | $546.59 | [Newegg listing](https://www.newegg.com/crucial-32gb-ddr5-4800-cas-latency-cl40-laptop-memory/p/N82E16820156293), PlatinumMicro offer for this kit |
| PNY CS2241 500 GB NVMe, M280CS2241-500-RB | $89.99 | [B&H product](https://www.bhphotovideo.com/c/product/1770753-REG/pny_m280cs2241_500_rb_5tb_cs2241_m_2_nvme.html/overview) |
| Parts total | **$1,675.57** | Retail example. Prices and availability can move. |
| Rounded budget per 32 GB PC | **$1,700** | Round up to the next $100. |

The SSD is a sizing choice for one copy. A production fleet may need different storage. This is a parts budget, with no assumed discount. Networking, assembly, power, cooling, tax, licenses, depreciation, support, staffing and provisioning are excluded. The comparison does not establish cost per token, cloud rental savings or lifetime cost. Enter a purchase quote in the **hardware savings** section of the calculator, or enter zero for the incremental purchase price of an already-owned PC.

The 64 GB estimate for the earlier Inkling test uses the same barebone and SSD, with a [Crucial CT2K32G48C40S5 2 × 32 GB kit](https://www.newegg.com/crucial-64gb-ddr5-4800-cas-latency-cl40-laptop-memory/p/N82E16820156294) at $1,099.00. [ASRock lists two memory slots](https://www.asrockind.com/en-gb/NUC%20BOX-358H) with capacity for this configuration. The $2,227.98 parts estimate rounds to **$2,300 per PC** or **$25,300 for eleven**. This is a comparable build budget. The study did not report acquisition prices or test one H100 on Inkling.

### Arithmetic

Let G and P be unrounded median aggregate decode tokens/s for the GPU and one PC at the same concurrency c per device. Let f be the fraction of standalone throughput retained by the fleet. With PC price U and H100 price H, use the following equations.

~~~text
PC count N            = ceil(G / (P × f))
Active requests       = N × c on the fleet, c on the H100
Projected throughput  = N × P × f
Fleet purchase price  = N × U
Savings in dollars    = H − N × U
Percent saved         = 100 × (H − N × U) / H
Whole-dollar limit    = floor(H / N) per PC to stay within budget
~~~

The [cost export](../derived/hardware-costs.csv) retains negative savings. It covers PTL 1 and PTL 2 at 1, 2, 4 and 8 streams, plus the separate 8–64 stream experiment on PTL 1. For each point we price both 100% and 90% retention. Only H100 comparisons are priced. The 90% case tests sensitivity to overhead. We did not measure at fleet scale.

| PTL 1, 8 streams per device | PCs at 100% | Fleet requests | Cost | Difference vs. $25k | PCs at 90% | Difference at 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 12B IT | 13 | 104 | $22,100 | $2,900 less | 14 | $1,200 less |
| Qwen3 14B | 13 | 104 | $22,100 | $2,900 less | 15 | $500 more |
| gpt-oss-20b | 24 | 192 | $40,800 | $15,800 more | 26 | $19,200 more |
| Qwen3.6 27B | 12 | 96 | $20,400 | $4,600 less | 13 | $2,900 less |
| Qwen3 30B-A3B Instruct 2507 | 10 | 80 | $17,000 | $8,000 less | 11 | $6,300 less |
| Qwen3.6 35B-A3B | 11 | 88 | $18,700 | $6,300 less | 12 | $4,600 less |

On Qwen3 30B, ten PCs project to 1,026.08 tok/s if all 80 requests are active and scaling is linear. They must retain at least 90.62% of the summed standalone rates to reach the H100’s 929.80 tok/s. At 90% the count rises to eleven. The two real PCs served 197.89 tok/s together at 16 active requests. We did not run ten machines together. Eighty requests keep all ten at the stated load. A [mixed allocation](DATA.md#how-much-simultaneous-work-would-fill-the-gap) of 70 requests would just clear the target with less than 1% headroom. With **eight total** requests the best tested allocation projects to 264.46 tok/s. None of the six PTL 1 models reaches H100 throughput at equal total demand.

The GPU’s available parallelism matters. With the [larger scheduler](../derived/load-matched.csv) and 64 active requests **on each device**, Qwen3 30B reached 4,483.23 tok/s on the H100 and 259.47 on PTL 1. That projects to 18 PCs handling 1,152 requests and $30,600 in hardware, a $5,600 premium. The higher-load experiment repeats the eight input texts without prefix caching. Keep it separate from the headline experiment. Neither load establishes peak throughput.

## What fits and what was measured

The [sharding table](../derived/sharding.csv) records **one model copy**, RAM per PC, layer counts, streams, input/output sizes, statistic and range. The [individual trials](../derived/sharding-trials.csv) retain one row per timed request for the new two-PC study and one-PC controls. The [figure](../report/sharding.svg) compares one response at a time.

| Model | Smallest demonstrated layout for these weights | Decoder layers per stage | Evidence |
| --- | --- | --- | --- |
| Gemma 4 12B IT | 1 × 32 GB | 24 + 24 | [Lab](../raw/sharding/gemma12) |
| Qwen3 14B | 1 × 32 GB | 20 + 20 | [Lab](../raw/sharding/qwen14) |
| gpt-oss-20b | 1 × 32 GB | 12 + 12 | [Lab](../raw/sharding/oss20) |
| Qwen3.6 27B | 1 × 32 GB | 32 + 32 | [Lab](../raw/sharding/qwen27) |
| Qwen3 30B-A3B Instruct 2507 | 1 × 32 GB | 24 + 24 | [Lab](../raw/sharding/qwen30) |
| Qwen3.6 35B-A3B | 1 × 32 GB | 20 + 20 | [Lab](../raw/sharding/qwen35) |
| Llama 3.3 70B Instruct | 2 × 32 GB | 40 + 40 | [Lab](../raw/sharding/llama70) |
| Qwen3.5 122B-A10B | 3 × 32 GB | 16 + 16 + 16 on three | [Earlier Windows runs](../raw/sharding/archive/ecg.json) |
| Inkling 975B, 41B active | 11 × 64 GB | Six layers per PC | [Earlier research system](../raw/sharding/archive/inkling.json) |

A working layout is specific to a model, numerical format, distributed runtime, memory budget, prompt length and concurrency. The table does not establish a universal minimum for a parameter count. Smaller active parameter counts in mixture-of-experts models can reduce computation per token. All required expert weights must still be available. Longer contexts and larger batches can require additional memory.

**30B.** Two PCs running separate complete copies served 16 requests at 197.89 tok/s in total. In the staged engine, one reply ran at 29.78 tok/s on PTL 1 alone and 20.94 tok/s across the pair. The split reduced the one-reply rate by 29.7%. All five decoded texts were identical between placements. The 33.06 tok/s single-stream result in the price study came from Cascadia’s continuous batching engine.

The 14B plain prompts produced numeric lists. Using the chat template, the model reached 7.15 tok/s on PTL 1 and 4.69 on the pair. See the [output checks](../derived/sharding-output-checks.csv). We did not grade response quality.

**70B.** The [community Llama 3.3 70B INT4 conversion](https://huggingface.co/Morteza89/llama-3.3-70b-instruct-int4-ov/tree/08bbdee58f6e9744b4b6efd523cfbd45e4f224a6) contains 37,669,847,117 bytes of weights before runtime buffers or KV state. This exceeds even 32 GiB of physical RAM. Two 32 GB machines are the smallest possible resident layout for this release on the tested PCs. The source revision of the original pre-conversion checkpoint was not documented. We pin the conversion, tokenizer and workload. No model weights are distributed here. Consult the upstream Llama license for use.

**122B.** The [earlier 32 GB study](https://github.com/labscommunity/cascadia-ecg-bench/blob/b1a610596b2a57aa3e58982e64b789169e054f7f/report/one-pager.md) used a custom OpenVINO build of Qwen3.5-122B-A10B-GPTQ-Int4. Its [62.6 GB language model](https://github.com/labscommunity/cascadia-ecg-bench/blob/b1a610596b2a57aa3e58982e64b789169e054f7f/report/report.md) alone exceeds two 26.1 GiB GPU budgets combined. Three stages fit the raised memory windows. A 2 ms GPU keep-alive on the study branch produced 10.54 tok/s at the medium prompt. The disabled control reached 2.64 tok/s. Hardware settings and the engine revision materially affect the result.

**975B.** [Cascadia’s Inkling study](https://github.com/labscommunity/cascadia-inkling-panther-lake-paper/tree/6493ed8d917d195b36589811d7322855ddf17bdb) used a custom resident engine on eleven X7 358H machines, each with 64 GB, and gigabit Ethernet. The measured deployment establishes feasibility. It did not search for a minimum. At 1, 8 and 88 streams it produced 7.96, 18.60 and 60.29 aggregate decode tok/s respectively. The two concurrent rates are fleet totals.

There is no matched H100 measurement for 70B, 122B or 975B. Pricing a pipeline describes the cost of hosting a single copy. Do not interpret that price as the cost of matching an H100.

## Comparability

The original independent-copy study used the same 512 input IDs on Intel and NVIDIA for each workload. Intel used OpenVINO INT4, with Cascadia for 14B, 20B and 30B and direct OpenVINO GenAI for 12B, 27B and 35B. NVIDIA used vLLM on CUDA with BF16, except gpt-oss with MXFP4 experts and BF16. This tests deployed systems. It does not isolate silicon, prove equal quality, or measure power. Qwen3 14B often generated numeric lists on the plain prompt. See the [chat control](../derived/chat-control.csv).

All **new sharding comparisons** use unmodified Cascadia v0.2.7 workers on the OpenVINO GPU path. The [matched control](../derived/placement-comparison.csv) uses the same remote streaming client and engine for both layouts. In the two-PC case each worker owns a separate layer group. The Qwen3.6 engine adds five control tokens on both layouts. For these two models even the exported stage files match. Other engines compile one whole graph or two partial graphs. A rate difference cannot be attributed entirely to network latency. The single-PC control in the sharding section uses a different serving path from the independent-copy study. Both gpt-oss-20b placement runs use a [checked expansion of the attention operation](SHARDING_PROTOCOL.md#the-gpt-oss-attention-operation) to support the GPU plugin. Some export tooling is experimental. The staged workers use one active sequence at a time. We do not multiply a single split rate by eight. See the [reproduction guide](SHARDING_PROTOCOL.md).

The **archive rows** come from two different historical experiments. They use different prompts, software and measurement clocks. Their trial ranges describe only their own experiments. For example, the older Windows-only 35B study yielded 33.18, 20.08 and 17.75 tok/s at one, two and three PCs. It cannot serve as a third trial of the new Linux/Windows tests.
