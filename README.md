# Intel decode throughput

This private study asks how many independently serving Intel PCs can match one NVIDIA accelerator for a specified model and load. It separates single-request speed from aggregate output across concurrent requests. Testing is in progress. The H100 SXM measurements use the original source release with identical input IDs. GPU and PC deployments use different precision and runtimes. The device counts are projections.

- [One-page PDF](report/intel-decode.pdf) summarizes the one-stream and eight-stream results.
- [Offline calculator](report/capacity.html) uses the measured rates for all four loads. Download the raw file and open it locally. An entered target is a planning scenario.
- [Per-device medians](derived/summary.csv) include the observed range, coefficient of variation, time to first token and end-to-end throughput. [All cohorts](derived/cohorts.csv) include warm-ups.
- [H100 rates](derived/reference.csv) and [capacity estimates](derived/capacity.csv) include unrounded ratios, observed sensitivity bounds, the traffic needed to sustain that capacity, and the separate fixed-demand calculation.\n- [Raw evidence](raw) includes prompts, outputs, token timestamps, engine flags and worker logs. [Workload packets](workloads) provide replayable input IDs checked against both tokenizers.
- [Model selection and hardware](docs/RESEARCH.md), [test protocol](docs/PROTOCOL.md), [CUDA replay](docs/REFERENCE.md), [host checks](docs/HOSTS.md) and [exclusions](docs/EXCLUSIONS.md) explain scope, tradeoffs and known limits.
- [Intelinside export](intelinside/README.md) documents private previews, the two missing catalog entries and the explicit publishing commands. Nothing is posted by the build.

## Reading the study

Divide a target's median decode tokens per second by the matching device median and round up. Use the same model release, prompt tokens, output length, timing rule and number of streams **per device**. Count one complete PC per independent replica. A projection of five devices at eight streams each assumes 40 active requests. Holding the queue to eight requests is a different constraint. The calculator handles both cases.

Extra replicas cannot accelerate a single answer. Eight streams is a load point. It does not establish peak GPU capacity. These tests use warm models, 512-token English prompts, 256 generated tokens, greedy decoding and five timed cohorts at each of 1, 2, 4 and 8 streams. All primary Intel measurements run on one GPU through Cascadia or the OpenVINO GenAI step API. The PDF labels each path.

## Rebuild offline

Use Python 3.12 from the repository root. Once the rendering dependencies are installed, these commands need no network or device access.

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r config/report-requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/build.py
shasum -a 256 -c SHA256SUMS
~~~

To check both upload formats, pass local copies of the [site file schema](https://github.com/labscommunity/intelinside/blob/main/results/schema.json) and [OpenAPI document](https://www.intelinside.ai/api/openapi.json) as `--file-schema` and `--openapi`. The command validates the actual curves and example request structures offline. The placeholder numeric rig ID stays in memory. For a read-only live catalog check use `python3 scripts/intelinside.py --catalog`.

## Run on a benchmark machine

Use a clean host-specific folder containing just `config/` and `scripts/`. The committed `raw/` tree is the evidence archive. The runners refuse to overwrite a prior run. The example assumes the machine is the configured Linux Alpha system and the operator has checked for other use.

~~~sh
python3 scripts/stage.py runtime
python3 scripts/run.py alpha qwen14 --download
python3 scripts/run.py alpha oss20 --download
python3 scripts/run.py alpha qwen30 --download
~~~

On Windows, use the local Python executable and the `beta` system label. For split exports, install the pinned OpenVINO packages in a dedicated Python 3.12 environment on the worker and run these commands.

~~~sh
python3 -m venv ov
ov/bin/python -m pip install -r config/direct-requirements.txt
ov/bin/python scripts/direct.py alpha gemma12 --download
ov/bin/python scripts/direct.py alpha qwen27 --download
ov/bin/python scripts/direct.py alpha qwen35 --download
~~~

Use the corresponding Python executable on Windows. Only one worker runs at a time. The manifest pins SHA-256 checksums for large files and Git object hashes for small files. Previously staged matching directories are reused. The launcher checks for conflicting workers, low host memory and a `PAUSE` file. GPU allocation limits can still prevent a run. There is no automatic CPU fallback. See [host checks](docs/HOSTS.md) for the additional conditions on the shared Lunar Lake system. That unit requires `config/guard-requirements.txt` and the idle guard in `scripts/run.py`. Capture the entire console log there. A guard stop ends the queue.

Copy the finished host directory, including `worker.log`, `run.json`, `prompts.json` and `trace.jsonl`, into a separate staging area on the controller. Import with `python3 scripts/import_run.py STAGING/alpha-qwen14` using the actual path. For Lunar Lake supply `--guard-log STAGING/controller.log` as well. Analysis rejects short completions, incomplete cohorts, inconsistent flags, model or prompt mismatches and duplicate primary measurements. Preserve a failed run separately for diagnosis. Rebuild after each successful import.

The [workload generator](scripts/workloads.py) is optional. Regeneration requires `config/workload-requirements.txt` and internet access for the pinned public tokenizer files. The CPU tokenizer check generates no throughput scores. Model weights, executables, cloud credentials and downloaded runtimes are excluded from Git.
