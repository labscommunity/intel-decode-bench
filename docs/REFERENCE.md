# CUDA reference and repeatability

## Scope

The controller used dedicated, already allocated Lambda instances. There is no rental or termination command in this repository. The H100 reported one NVIDIA H100 80GB HBM3, 81,559 MiB visible, MIG disabled, no compute clients, 0 MiB used and 0% GPU utilization at the first check. The Ubuntu 24.04.5 guest reported 26 Xeon Platinum 8480+ vCPUs, 221 GiB RAM and NVIDIA driver 580.105.08. Device details accompany every capture. No CUDA checkpoint conversion, tensor parallelism, CPU offload or speculative decoding is used.

The GH200 reported a Grace Arm host and one GPU with 97,871 MiB visible to CUDA. Its driver-reported device name includes “480GB”. The capacity used here is the 96 GB GPU allocation. The Quadro RTX 6000 reported 23,040 MiB on a Turing GPU. The Quadro’s Qwen3 14B runs use the official AWQ weights with FP16 activations. Both systems use the same driver and vLLM version as the H100. The [device manifest](../config/reference-hardware.json) records guest resources, while the raw captures include the engine settings and resolved dtype.

The Python [vLLM engine](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/llm_engine.py) exposes cumulative token IDs after each step. We verify the input IDs against the [packets](../workloads) and check both count and finish reason. This path uses the original NVIDIA-side checkpoint or the Qwen-published AWQ variant. The Intel path uses an OpenVINO conversion of that source. The source revision may be later than the IR conversion. A shared model release and identical input IDs are the comparison criteria. The tests do not assert byte-identical weights or equal numerical quality.

## Repeating a capture

1. Reserve an idle **single** GPU. Check the device name and memory, confirm MIG is disabled and look for current workloads. Verify that staging space exceeds the checkpoint size plus setup headroom. Keep the machine dedicated for the run. The runner repeats the GPU preflight before inference.
2. Copy the `config`, `workloads` and `scripts` directories to a new private scratch directory. Only public model files and synthetic inputs are needed. Keep the existing evidence and keys off the GPU host. Install in an isolated Python 3.12 environment. Use the [x86 CUDA lock](../config/cuda-requirements.txt) for H100 or Quadro and the [Arm CUDA lock](../config/gh200-requirements.txt) for GH200.
3. Run one model at a time with a time limit appropriate for the allocation. On-demand instance billing continues while the machine is provisioned. A stopped client or closed SSH session does not release the instance. Track paid time using [Lambda's billing rules](https://docs.lambda.com/public-cloud/billing/). Termination is a separate operation by the instance owner.

~~~sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/cuda-requirements.txt
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
export HF_HOME="$PWD/cache/hf" VLLM_CACHE_ROOT="$PWD/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor"
export XDG_CACHE_HOME="$PWD/cache/xdg" TRITON_CACHE_DIR="$PWD/cache/triton"
python scripts/reference.py h100 qwen30 --stage-only
timeout -k 30s 1000s python -u scripts/reference.py h100 qwen30
~~~

Use `gh200` for the 96 GB Grace Hopper allocation, `rtx6000 qwen14` for Quadro, or `b200` for an identified future B200. The other model keys are `qwen14`, `oss20`, `gemma12`, `qwen27` and `qwen35`. Staging uses revision-pinned public files with local checksum verification. The model loader runs in offline mode after staging. The first use of some kernels can require compilation or fetching vendor binaries. Model setup, compilation, prompt calibration and warm-up are outside all timed cohorts. The runner writes a new capture folder, checks a `PAUSE` file between cohorts and refuses to replace an existing capture.

Copy the four evidence files for each completed run to the controller, then execute from the private study root.

~~~sh
python3 scripts/import_run.py --reference STAGING/h100-qwen30
.venv/bin/python scripts/build.py
~~~

Validate transfers before releasing compute or deleting scratch files. The collector refuses a hardware mismatch, changed reference revision, non-unit increments, short output, wrong prompt IDs, duplicate samples and truncated runs. CUDA points, cohort data and ratios are in `derived/reference.csv`, `derived/reference-cohorts.csv` and `derived/capacity.csv`. The reference files contain timestamps and telemetry. Console output containing paths, host identity or network configuration is excluded.

## Interpreting a comparison

Each input, output length, model release and per-device load must match. The capacity table reports the exact ratio and integer ceiling. The lower and upper columns divide the extremes in opposite directions to show how a result near an integer boundary can shift by one or more PCs. In the fixed-demand columns a blank PC count means the tested allocations could not reach the reference with that many total requests. In that case `fixed_demand_tps` and `fixed_allocation` identify the best observed-load projection.

For the optional [higher-concurrency check](PROTOCOL.md#larger-gpu-queues), append `--load-study` to the reference invocation for `qwen14` or `qwen30`. Run it as a separate process. The output directory ends in `-load`. Use `python3 scripts/import_run.py --load-study STAGING/h100-qwen30-load` after copying it back. Build again to regenerate the separate scenario table.

## Time-limited suite

On a newly allocated, idle Linux host, the [suite runner](../scripts/reference_suite.py) stages the six checkpoints and runs one GPU process at a time. It uses the same single-model runner and inputs. Set an absolute Unix time in seconds for `BENCH_DEADLINE` within the remaining budget and leave enough time to recover evidence and terminate. Run from the isolated project folder. Start the staging command first. Once the first command has started checking the device, the capture command can run in a second session on that machine. It waits for verified files and rechecks idleness before every launch.

~~~sh
python3 scripts/reference_suite.py stage gh200 --deadline "$BENCH_DEADLINE"
.venv/bin/python scripts/reference_suite.py capture gh200 --deadline "$BENCH_DEADLINE" --wait-for-stage
~~~

Use `h100` for an H100 host. For the time-limited Quadro run use `stage rtx6000` with `--runs qwen14` and `capture rtx6000` with `--runs qwen14 qwen14-chat`. Staging needs only system Python and curl. Inference requires the pinned dependencies. Default capture order is the six primary curves, the two higher-load controls and the chat control. A `--runs` list can restrict a run to selected keys. The controls use `qwen14-load`, `qwen30-load` and `qwen14-chat`. GNU timeout bounds each child process. A job deadline does not cancel an allocation. Check all logs for failures and confirm the GPU has no active clients before release.
