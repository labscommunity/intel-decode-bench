# Unscored observations

These checks and failures are kept separate from the main five-repeat corpus.

| Device | Check | Disposition |
| --- | --- | --- |
| Beta | Qwen3 30B Instruct 2507, 10 tokens | Verified one increment per streamed token and final usage before timing. The worker log includes this diagnostic. |
| Alpha and Beta | Gemma 4 12B IT and the Beta 35B split IR | Cascadia 0.2.7 rejects the VLM directory with continuous batching. See the [explicit check](https://github.com/labscommunity/cascadia/blob/4f02d54fc7cea511060d3369251f921b022d2115/crates/cascadia-engine-openvino/src/genai.rs#L241-L255). No throughput result from the rejected launches. |
| Beta | Qwen3.6 27B first attempt | 12,838 MiB free while a 35B compatibility check was loading. The memory guard stopped startup. No rates were recorded. |
| Beta | Direct OpenVINO Qwen3.6 35B probe | Two short checks to establish API compatibility and exact prompt counts. The 8-token probe cannot be compared to the timed 256-token rows. |
