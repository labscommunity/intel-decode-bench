**Subject**  Cascadia on Panther Lake — H100 throughput, hardware cost and sharding

Hi Abdullah,

For Qwen3 30B, we measured 102.61 decode tokens/s on one 32 GB Panther Lake PC running Cascadia and 929.80 on one H100 SXM, each serving eight simultaneous requests. At that load, ten PCs project to match the GPU. At $1,700 per PC, that’s $17,000 in hardware, **$8,000 less (32%)** than the assumed $25,000 accelerator price.

The savings depend on demand. The PCs would serve 80 independent requests while the H100 serves eight. With only eight requests total, the PCs project to 264.46 tokens/s. In a separate test at 64 requests per device the same calculation calls for 18 PCs, or $5,600 more than the GPU. These are equipment estimates assuming linear scaling. They exclude the GPU host server and operating costs.

We also measured **one model split across PCs**. Each 12B–35B model fit on one PC and decoded faster there. Splitting them across two reduced single-response speed by 4.9% to 35.8%. Using the same Cascadia engine for both layouts, Qwen3 30B ran at 29.78 tokens/s on one PC and 20.94 across two. Llama 3.3 70B required two 32 GB PCs for the tested weights and ran at 1.76 tokens/s. Earlier Cascadia studies measured 10.54 tokens/s on Qwen3.5 122B across three 32 GB PCs and 7.96 on Inkling 975B across eleven 64 GB PCs. Those larger runs used different workloads and have no matched H100 results.

The attached page lists each model’s throughput, hardware budget and tested layout. The calculator lets you substitute purchase quotes and allow for scaling losses.
