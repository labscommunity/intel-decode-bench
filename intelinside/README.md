# Sharing measured curves on intelinside.ai

Nothing in this project publishes on a timer or on a Git push. The private repo stores full, per-token evidence. The leaderboard accepts component measurements, run conditions and optional public links. A PDF file, raw logs and a private repository URL are not part of a result upload.

## Prepare files for review

From the project root, use Python 3.11 or newer. This command reads the current public catalog and prepares a local draft. It does not need a key.

~~~sh
python3 scripts/intelinside.py --catalog --stage-ready .work/ready
~~~

Open `.work/ready/results/t8/` to review the JSON. The folder contains primary curves with a matching model, hardware, quantization and runtime in the live catalog. The filenames replace lab aliases with PC A and PC B. Add `--include-controls` to include separate prompt, engine and high-load runs. Use a new output directory for each review. If a catalog entry is missing, the command lists it, leaves that curve out and keeps its original in the private archive. Rerun after any approved catalog update. The catalog check does not verify account ownership, rig registration or prior submissions.

For a report, calculator and aggregate tables, use [the website package](#share-a-one-page-report-and-calculator). Keep these separate from the leaderboard submissions.

## Preview

To refresh the full private archive and see catalog coverage without staging a draft, run the following commands.

```sh
python3 scripts/analyze.py
python3 scripts/intelinside.py --catalog
```

The second command regenerates one result file per verified rig and model under `intelinside/results/t8`. Its only network action is to read the public catalog. Each primary curve has a single-stream observation and aggregate points for 2, 4 and 8 streams. The separate higher-load sensitivity curves end in `-load` before the file suffix. They use a 64-token warm-up and a larger scheduler at 8, 16, 32 and 64 simultaneous requests. The 8-stream point on each is an independent control. Use a separate batch for each curve. A `-ov-engine` run is the Qwen3 30B direct OpenVINO control that checks sensitivity to the serving interface. A `-chat` run is a second Qwen3 14B curve with the one-turn format and thinking off. Its notes distinguish it from the plain continuation. The public metadata includes system details, the model weight digest, prompts and output **lengths**, run date, runtime flags, median rates, fastest and slowest repeats, and median TTFT. The source texts, outputs, network addresses and local file paths stay private.

NVIDIA reference captures are exported on separate GPU rigs, with vLLM, the source model revision and their actual formats. H100 and GH200 use BF16 or MXFP4. The Quadro RTX 6000 uses the Qwen-published AWQ INT4 release and reports its own repository, digest, quantization and FP16 activations. A GPU-only rig describes the one visible accelerator. The host CPU and available RAM are recorded in its notes. An Intel rig includes its host CPU and integrated GPU. Paired runs and projected counts are not represented as individual device results.

The live catalog at the start of the study lacked Qwen3 14B and Qwen3 30B-A3B Instruct 2507. The latter is a separate checkpoint from the existing base board. The accompanying [catalog patch](catalog.patch) adds both IDs with INT4 and BF16, AWQ 4-bit for Qwen3 14B and distinct GPU IDs for GH200 96 GB and Quadro RTX 6000 24 GB. It keeps the Turing card separate from Ada and Blackwell. Apply it to a clean copy of [labscommunity/intelinside](https://github.com/labscommunity/intelinside) with `git apply /path/to/intel-decode-bench/intelinside/catalog.patch` and run `npm --prefix frontend run catalog:validate`. Have the catalog change reviewed, merged and deployed before posting those points. The other boards are independent. The site treats model-specific quant lists as suggestions. Its [catalog implementation](https://github.com/labscommunity/intelinside/blob/24c4a6497b1d985ea730420acb9d13a622e5d2fc/frontend/src/catalog/index.ts#L421-L427) permits a globally registered quant even if it is absent from a particular model’s suggestions.

## API

1. For an approved public submission, sign in at [API keys](https://www.intelinside.ai/settings/api-keys), create a read/write personal key and provide it to the process as `INTELINSIDE_API_KEY`. Never put it in a result file, shell command history or Git.
2. Use the registered rig for the actual unit. Review the JSON under `intelinside/rigs`. If the right rig is missing, `python3 scripts/intelinside.py --register beta` publishes that one rig and prints its ID. Registration is separate from measurements. The script does not assume a previously published 32 GB NUC with different memory or OS is this machine.
3. An authenticated preflight reads the account, catalog, owned rigs, and selected rig. The next example uses a shell variable containing the actual numeric rig ID. Replace the run slug when uploading other models. The first command is read-only. The second publishes one curve.

```sh
python3 scripts/intelinside.py --check --run beta-qwen30 --rig "$RIG_ID"
python3 scripts/intelinside.py --publish --run beta-qwen30 --rig "$RIG_ID"
```

The script recomputes results from the raw captures and sends a single atomic `sameRun` batch to [the official API](https://www.intelinside.ai/api/openapi.json). If a request times out, rerun it with exactly the same data and rig. The request digest supplies a stable idempotency key. Receipts expire after 30 days. Check the live rig before reposting old records or changed data. Save returned URLs. The uploader has no edit or delete route.

## File workflow

As an alternative, copy only the approved JSON files from the local review folder into the matching `results/t8/` folder in a clean checkout of the public leaderboard. The rig names must match rigs registered to the PR author. Numeric IDs can replace names. From that checkout run `node frontend/scripts/validate-results.mjs --author t8 results/t8/FILE.json` with the actual filename. The [official submission workflow](https://github.com/labscommunity/intelinside/tree/main/results) verifies author and rig ownership. Merging imports the measurements. Use one submission method per point to prevent duplicates.

## Share a one-page report and calculator

The API accepts individual device results. To share the comparison itself, `scripts/build.py` also prepares [website.zip](website.zip) and the [file digests and proposed URL](website.json). These are a **private preview**. There is no network write. This optional package contains a separately rendered PDF, an interactive calculator, comparison tables, methodology, sources and aggregate CSVs. It labels the two Panther Lake machines PC A and PC B. It omits the private GitHub link, lab aliases, service information, local paths, prompts, outputs and token traces.

Review the package before any public release. To test it in a separate, clean intelinside checkout, unpack at the checkout root. The archive contains only the versioned subdirectory underneath `frontend/public/docs/`. That directory is served as static files under the site's [current routing configuration](https://github.com/labscommunity/intelinside/blob/main/frontend/vercel.json).

~~~sh
unzip -n /path/to/intel-decode-bench/intelinside/website.zip
npm --prefix frontend ci
npm --prefix frontend run build
~~~

Open the new `index.html` under `frontend/dist/docs/` and check the file links. The links in the PDF point to the proposed hosted location. Only after approval, include the single reviewed `frontend/public/docs/decode-…` directory in the normal site pull request and deployment process. Do not copy this private repository or its raw evidence to that checkout. The preview path includes a content digest so revised study data can have its own permanent link. Confirm the proposed URL works before citing it. The leaderboard file format accepts an optional top-level `evidenceUrl` set to the approved, live HTTPS page. Leave it out until then.
