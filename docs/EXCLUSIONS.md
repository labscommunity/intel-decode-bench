# Unscored observations

These checks and failures are kept separate from the main five-repeat corpus. PTL 1 is Panther Lake Machine 1 (Ubuntu). PTL 2 is Panther Lake Machine 2 (Windows 11).

| Device | Check | Disposition |
| --- | --- | --- |
| PTL 2 | Qwen3 30B Instruct 2507, 10 tokens | Verified one increment per streamed token and final usage before timing. The worker log includes this diagnostic. |
| PTL 1 and PTL 2 | Gemma 4 12B IT and the 35B split IR on PTL 2 | Cascadia 0.2.7 rejects the VLM directory with continuous batching. See the [explicit check](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L241-L255). No throughput result from the rejected launches. |
| PTL 2 | Qwen3.6 27B first attempt | 12,838 MiB free while a 35B compatibility check was loading. The memory guard stopped startup. No rates were recorded. |
| PTL 2 | Direct OpenVINO Qwen3.6 35B probe | Two short checks to establish API compatibility and exact prompt counts. The 8-token probe cannot be compared to the timed 256-token rows. |
| PTL 1 and PTL 2 | Gemma 4 12B without its turn markers | Both eight-request warm-ups returned at least one blank decoded sequence. Other warm-up outputs were degenerate. Excluded, including all short traces. Use the [official one-turn template](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/chat_template.jinja) for the revised prompt packet on every platform. |
| PTL 1 | Gemma 4 with template, 1 GB cache | At eight streams one request contributed 172 of 255 possible post-first tokens. Its longest gap was 11.12 seconds and it failed the 70% overlap rule. Preserve the attempt and retry the full sweep with on-demand cache allocation. |
| PTL 1 and PTL 2 | Qwen3.6 27B direct, 1 GB cache | PTL 1 required a larger reserved linear-attention cache. The Windows runtime on PTL 2 rejected the fixed request against available GPU memory. Retry both with on-demand allocation. |
| Lunar Lake | Gemma 4 with on-demand blocks | The OpenVINO worker exited during the first four-stream cohort. Windows reported exception 0xc0000005 in openvino.dll. The service counters stayed unchanged and no display reset was recorded. Excluded all warm-ups and both finished cohorts. A separate attempt uses a fixed 3 GB cache after a fresh idle check. |
| PTL 1 + PTL 2 | gpt-oss-20b paired setup, two attempts | Both stopped before timing. During the first 64-token warm-up, PTL 2 decoded 27 of 63 post-first tokens in the common window on [attempt one](../raw/excluded/pair-oss20-1) and 39 on [attempt two](../raw/excluded/pair-oss20-2). Both fall short of 70%. The next run uses 192 warm-up tokens. We retain the original overlap check and all 256-token measurement settings. |
| PTL 1 + PTL 2 | gpt-oss-20b paired sweep, [third attempt](../raw/excluded/pair-oss20-3) | All 192-token warm-ups passed. In the fifth one-stream-per-PC cohort, PTL 2 contributed 178 of 255 possible post-first tokens to the common interval. The minimum is 179. The entire sweep was excluded. The trace shows 13 successive PTL 2 gaps over 100 ms. One of the standalone PTL 2 single-stream repeats also slowed, to 16.9 tokens/s. We retained that complete observation under the single-device protocol. We did not establish a cause. |

## Sharding checks

The first Gemma 4 12B two-stage warm-up stopped at the API prompt-count check. The API reported zero. The stage log showed 512. No timed requests had started. The final harness preserves the API usage object and checks the worker count after every request. It rejects missing stage evidence. The original Gemma exporter also expected a per-layer embedding file absent from the unified 12B release. The limited [export patch](../scripts/gemma12-unified.patch) is applied to a separate copy of the exporter.

The complete Gemma controller-relay run is retained as a transport control. Its five timed requests are independent of the five direct peer trials. Neither this control nor any sharding row enters the independent-copy fleet estimates or the site’s single-device submissions.

Two gpt-oss-20b pipeline startups with the original six-input attention operator stopped during loading. No request was timed. The second attempt captured the device error. OpenVINO’s GPU transpose fusion accepted at most five attention inputs. The research exporter now expresses the same operation using elementary OpenVINO operators, retaining the learned sink in the softmax denominator. See the [operator checks](../raw/sharding/exports/oss-attention.json) and [protocol](SHARDING_PROTOCOL.md#the-gpt-oss-attention-operation). The original standalone serving runs remain unchanged.
