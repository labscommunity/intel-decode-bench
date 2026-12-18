# Client GPU decode benchmark

Private research repository. Cascadia v0.2.7 runs the OpenVINO GenAI continuous batching pipeline on one integrated GPU. We measure one, two, four and eight concurrent requests. Each receives a distinct 512-token prompt and generates 256 tokens. Prefill and generation are measured separately. We compare the median of five measured cohorts after a separate warm-up at each concurrency.

Hardware counts are estimates of independent-request capacity. Combining devices serving separate requests cannot shorten one autoregressive response. No public submission runs automatically.
