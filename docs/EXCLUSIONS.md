# Unscored observations

These checks and failures are kept separate from the main five-repeat corpus.

| Device | Check | Disposition |
| --- | --- | --- |
| Beta | Qwen3 30B Instruct 2507, 10 tokens | Verified one increment per streamed token and final usage before timing. The worker log includes this diagnostic. |
| Alpha and Beta | Gemma 4 12B IT and the Beta 35B split IR | Cascadia 0.2.7 rejects the VLM directory with continuous batching. See the [explicit check](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L241-L255). No throughput result from the rejected launches. |
| Beta | Qwen3.6 27B first attempt | 12,838 MiB free while a 35B compatibility check was loading. The memory guard stopped startup. No rates were recorded. |
| Beta | Direct OpenVINO Qwen3.6 35B probe | Two short checks to establish API compatibility and exact prompt counts. The 8-token probe cannot be compared to the timed 256-token rows. |
| Alpha and Beta | Gemma 4 12B without its turn markers | Both eight-request warm-ups returned at least one blank decoded sequence. Other warm-up outputs were degenerate. Excluded, including all short traces. Use the [official one-turn template](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/chat_template.jinja) for the revised prompt packet on every platform. |
| Alpha | Gemma 4 with template, 1 GB cache | At eight streams one request contributed 172 of 255 possible post-first tokens. Its longest gap was 11.12 seconds and it failed the 70% overlap rule. Preserve the attempt and retry the full sweep with on-demand cache allocation. |
| Alpha and Beta | Qwen3.6 27B direct, 1 GB cache | Alpha required a larger reserved linear-attention cache. The Windows runtime on Beta rejected the fixed request against available GPU memory. Retry both with on-demand allocation. |
| Lunar Lake | Gemma 4 with on-demand blocks | The OpenVINO worker exited during the first four-stream cohort. Windows reported exception 0xc0000005 in openvino.dll. The service counters stayed unchanged and no display reset was recorded. Excluded all warm-ups and both finished cohorts. A separate attempt uses a fixed 3 GB cache after a fresh idle check. |
| Alpha + Beta | gpt-oss-20b paired setup, two attempts | Both stopped before timing. During the first 64-token warm-up, Beta decoded 27 of 63 post-first tokens in the common window on [attempt one](../raw/excluded/pair-oss20-1) and 39 on [attempt two](../raw/excluded/pair-oss20-2). Both fall short of 70%. The next run uses 192 warm-up tokens. We retain the original overlap check and all 256-token measurement settings. |
