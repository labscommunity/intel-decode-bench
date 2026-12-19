# Model and hardware selection

## Workload panel

The suite uses publicly downloadable, complete OpenVINO IRs so the Intel side has a reproducible export, tokenizer and quantization recipe. The model range covers both dense decoders and routed experts. The parameter count alone does not predict how much data a decoder reads per step. All tests use text only. The tables report just successful runs. See [the model manifest](../config/models.json) for immutable repository revisions, byte lengths, SHA-256 hashes for LFS files and Git object hashes for remaining files.

| Checkpoint | Why test it | Intel artifact |
| --- | --- | --- |
| [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) | Dense lower end from a different model family. The unified design makes it a useful compatibility check for a text-only server. | [OpenVINO INT4](https://huggingface.co/OpenVINO/gemma-4-12B-it-int4-ov) |
| [Qwen3 14B](https://huggingface.co/Qwen/Qwen3-14B) | Roughly 14.8B dense parameters with a conventional text path. A useful counterpart to the larger, sparsely activated Qwen3 checkpoint. | [OpenVINO INT4](https://huggingface.co/OpenVINO/Qwen3-14B-int4-ov) |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | Approximately 21B total and 3.6B active, giving a middle-sized expert model outside the Qwen family. The Intel IR is an INT4 conversion. The original MXFP4 release is distinct. | [OpenVINO INT4](https://huggingface.co/OpenVINO/gpt-oss-20b-int4-ov) |
| [Qwen3.6 27B](https://huggingface.co/Qwen/Qwen3.6-27B) | Larger dense case. The 35B variant gives a comparison with an expert-routed decoder from the same generation. | [OpenVINO INT4](https://huggingface.co/OpenVINO/Qwen3.6-27B-int4-ov) |
| [Qwen3 30B-A3B Instruct 2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507) | 30.5B total and 3.3B activated. Both lab hosts had matching weight hashes. The specific Instruct revision matters for reproducibility. | [OpenVINO INT4](https://huggingface.co/OpenVINO/Qwen3-30B-A3B-Instruct-2507-int4-ov) |
| [Qwen3.6 35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Upper bound, 35B total and 3B activated. A stress case for memory residency and recurrent-state support. | [OpenVINO INT4](https://huggingface.co/OpenVINO/Qwen3.6-35B-A3B-int4-ov) |

INT4 is the weight-compression label. Group sizes and uncompressed layers vary by checkpoint. Vision and multi-token prediction are outside the study. MTP companion files are omitted. Never average raw token rates across model families, since tokenizers, activated parameter counts and attention layouts differ.

## Hardware

The [Core Ultra X7 358H](https://www.intel.com/content/www/us/en/products/sku/245527/intel-core-ultra-x7-processor-358h-18m-cache-up-to-4-80-ghz/specifications.html) integrates Arc B390 graphics. The starting systems were two 32 GB Panther Lake NUCs with different OS and driver stacks. An idle [Core Ultra 7 258V](https://www.intel.com/content/www/us/en/products/sku/240957/intel-core-ultra-7-processor-258v-12m-cache-up-to-4-80-ghz/specifications.html) supplied the Lunar Lake comparison on Arc 140V graphics under an active traffic monitor. These are whole PCs running one GPU replica, without the NPU or a distributed pipeline. Memory configuration and driver allocation limits can materially change the 35B case. We leave them as found.

## Selecting a Lambda reference

One NVIDIA GPU per instance keeps the accelerator count unambiguous. The [Lambda instance table](https://lambda.com/instances) is the source for the shapes below. Availability in a particular region, taxes and account pricing are separate checks. The listing checked on 18 December 2026 showed single H100 SXM and B200 SXM6 instances with 26 vCPUs and 2.75 TiB storage. It listed 225 GiB host RAM and $4.89 per GPU-hour for the H100, and 360 GiB and $7.99 for the B200 before tax. These are public planning figures. Account pricing and actual billed time determine the bill. A listing does not guarantee stock.

| Candidate | Decision |
| --- | --- |
| H100 SXM, 80 GB | First choice for the requested Hopper comparison. The measured unit reported 80 GB HBM3. All six text workloads ran on one accelerator. It supplied the primary throughput measurements and the two high-load controls. |
| B200 SXM6, 180 GB | Best single-GPU Blackwell comparison in this catalog. The additional memory leaves more room for KV state and larger batches. There was no B200 available for the study. The runner accepts a future capture on the exact device. |
| GH200, 96 GB | Measured on one [Grace Hopper](https://www.nvidia.com/en-us/data-center/grace-hopper-superchip/) with a 64-vCPU Arm host. This is a second Hopper deployment. NVIDIA lists the [Grace CPU memory](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/) separately from the device’s HBM. The public one-GPU price was $2.59 per hour. |
| Quadro RTX 6000, 24 GB | Measured as a supplementary [Turing deployment](https://www.nvidia.com/en-eu/products/workstations/quadro/rtx-6000/). The one-GPU listing showed $0.69 per hour. Its 24 GB capacity distinguishes this card from the 48 GB Ada and 96 GB RTX PRO variants. |
| H100 PCIe, 80 GB | A separate hardware variant. Avoid substituting it when SXM is the requested reference. |
| H200, 141 GB | An alternative Hopper GPU with more [HBM capacity and bandwidth](https://www.nvidia.com/en-us/data-center/h200/). It was absent from the individual-instance table checked for this study. |
| GB300 NVL72 | A [72-GPU system with 36 Grace CPUs](https://www.nvidia.com/en-us/data-center/gb300-nvl72/). Neither this rack nor a single GB300 appeared in Lambda’s one-GPU table. A result for one Blackwell Ultra GPU would have to come from that GPU. |

The study used existing dedicated instances. The controller verified the GPU name, memory, MIG state, driver, idle counters and absence of GPU clients before loading each model. Every completed capture was copied off the instance and checked independently. [Lambda billing](https://docs.lambda.com/public-cloud/billing/) continues until instance termination. Closing SSH leaves billing active while the allocation remains provisioned. Account lifecycle management stays with the instance owner.

### Which instance to use for a repeat

Use **H100 SXM 80 GB** to answer a question that names H100. Use **GH200 96 GB** as a second baseline when the Arm software environment supports the workload. In this panel the GH200 delivered higher median decode rates in all 24 matched cells across six checkpoints and four primary loads. The smallest GH200 repeat exceeded the largest H100 repeat in each of those cells. These are two individual guests. The CPU, host architecture, memory system and runtime builds all contribute to the comparison.

| Release | GH200 gain vs H100 at one stream | At eight streams |
| --- | ---: | ---: |
| Gemma 4 12B IT | 12.1% | 12.9% |
| Qwen3 14B | 18.0% | 18.1% |
| gpt-oss-20b | 3.2% | 3.8% |
| Qwen3.6 27B | 19.5% | 18.5% |
| Qwen3 30B-A3B Instruct 2507 | 7.4% | 13.2% |
| Qwen3.6 35B-A3B | 9.6% | 11.1% |

The percentages divide each [GH200 median](../derived/reference.csv) by the H100 median for that release and load, subtract one and multiply by 100. For the next distinct generation, prioritize a dedicated **B200 SXM6** when available. Use the same inputs and separately label the accelerator. A B200 result would still leave a GB300-specific question open. For a short validation window, start with the 30B routed workload and the 14B dense control. Then add the larger dense 27B and the 35B routed stress test, followed by the other two model families.

## How the checkpoints fit

The [reference manifest](../config/reference-models.json) pins the source revisions. The two columns sum the byte counts for the source `.safetensors` files and the exported OpenVINO `.bin` files in this exact study. Values use decimal GB. Disk files omit the extra memory for activations, compiled kernels and KV state. Some split exports also contain non-text modules the language-only runner never invokes.

| Release | Source GB | Intel IR GB | Key test |
| --- | ---: | ---: | --- |
| Gemma 4 12B IT | 23.92 | 7.97 | Dense text with a model-specific turn template |
| Qwen3 14B | 29.54 | 9.71 | Dense text, with a separate prompt control |
| gpt-oss-20b | 13.76 | 12.59 | Mixed precision and expert routing |
| Qwen3.6 27B | 55.56 | 15.68 | Dense decoder and linear attention state |
| Qwen3 30B-A3B Instruct 2507 | 61.07 | 16.32 | Exact same model available across all three PCs |
| Qwen3.6 35B-A3B | 71.90 | 18.96 | Large routed checkpoint with a tight memory budget |

The primary illustration uses Qwen3 30B because both Panther Lake hosts already held matching weight files before testing. It can run through the stock [Cascadia OpenVINO path](https://github.com/labscommunity/cascadia/blob/v0.2.7/docs/engines/ov-genai.md) and it exercises expert routing. The dense 14B control distinguishes total parameter count from the active subset. A label such as 35B does not imply that every weight participates in each generated token. The estimates therefore stay separate by model.

### Why the Quadro has one result

The 29.54 GB Qwen3 14B BF16 checkpoint alone exceeds the Quadro’s 23,040 MiB visible GPU memory. The [official Qwen AWQ release](https://huggingface.co/Qwen/Qwen3-14B-AWQ/tree/31c69efc29464b6bb0aee1398b5a7b50a99340c3) fits in 9.98 GB of weight files. [vLLM documents AWQ on Turing](https://docs.vllm.ai/en/v0.35.0/features/quantization/). The runner verified the same tokenizer file digest as Qwen3 14B and replayed exactly the same input IDs for both raw continuation and chat. The [separate manifest](../config/rtx-reference-models.json) identifies the compressed release. It uses FP16 activations. We chose this single control to keep the metered test short. Blank cells denote untested combinations. A Quadro result cannot establish a per-generation hardware advantage at a fixed precision.

## Matching and interpretation

The three Cascadia cases have identical tokenizer JSON digests across the IR and original model. For the three split exports the tokenizer files differ. All 48 primary prompt sequences matched across the original tokenizer, export tokenizer and OpenVINO graph. A further eight sequences matched for the Qwen3 14B chat check. The [workloads](../workloads) contain every input ID. The [vLLM engine](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/llm_engine.py) receives those IDs directly. We observed one new token per continuing request per decoding step and checked actual [scheduler settings](https://docs.vllm.ai/en/stable/configuration/engine_args/) on each capture.

H100 and GH200 used BF16 weights except for gpt-oss-20b, which uses MXFP4 experts with BF16 tensors. The Quadro used the separately identified AWQ weights. The Intel side uses compressed OpenVINO IRs. A common release, prompt, timing rule and load make the deployed systems comparable for capacity planning. They leave open the effects of weight compression, quality and engine overhead. No public benchmark, theoretical bandwidth ratio or vendor speedup supplies a result cell. See the [measurement protocol](PROTOCOL.md) and [the complete per-load comparisons](../derived/capacity.csv).

## Additional evidence for sharding and price

The [equipment and placement analysis](COSTS_AND_SHARDING.md) names each part, source, assumption and pricing exclusion. Llama 3.3 70B was selected for the sharding-only extension because its pinned 37.67 GB INT4 weight file exceeds the full RAM of one 32 GB PC. It lets us test whether the two-stage layout expands capacity beyond the primary model panel. The [prior Windows and Inkling records](SHARDING_PROTOCOL.md#checking-historical-measurements) add evidence for larger configurations with different software and timing definitions. None of those three larger sizes has a measured H100 baseline in this study.
