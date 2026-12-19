"""Pin the sharding-only model and prepare its 512-token text continuation workload."""

import argparse
import json
from pathlib import Path
from stage import ROOT, fetch


def extra():
    return json.loads((ROOT / "config/shard-extra.json").read_text())["llama70"]


def stage_extra(folder, *, just_tokenizer=False):
    spec = extra()
    for f, meta in spec["files"].items():
        if just_tokenizer and f != "tokenizer.json":
            continue
        url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**spec) + f
        fetch(folder / f, url, meta)
        print(f, "verified", flush=True)


def packet(folder):
    import tokenizers
    from measure import text, PREFILL
    from workloads import digest

    tok = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    prompts = []
    inputs = []
    for i in range(8):
        pad = 60
        for _ in range(16):
            prompt = "<|begin_of_text|>" + text(i, pad)
            ids = tok.encode(prompt, add_special_tokens=False).ids
            if len(ids) == PREFILL:
                break
            pad += PREFILL - len(ids)
        if len(ids) != PREFILL or ids[0] != 128000 or ids.count(128000) != 1:
            raise ValueError("unexpected Llama tokenization")
        prompts.append(prompt)
        inputs.append(ids)
    spec = extra()
    # The single community conversion supplies the IR and tokenizer. No GPU comparison.
    return dict(
        source=spec["source"],
        source_revision=None,
        ir_revision=spec["revision"],
        tokenizers=tokenizers.__version__,
        prompt_sha256=digest(prompts),
        input_ids_sha256=digest(inputs),
        prompts=prompts,
        input_ids=inputs,
    )


def read_packet():
    from workloads import digest

    meta = json.loads((ROOT / "workloads/llama70.json").read_text())
    spec = extra()
    if (
        meta["ir_revision"] != spec["revision"]
        or meta["source"] != spec["source"]
        or meta["prompt_sha256"] != digest(meta["prompts"])
        or meta["input_ids_sha256"] != digest(meta["input_ids"])
        or len(meta["prompts"]) != 8
        or len(meta["input_ids"]) != 8
        or not all(len(ids) == 512 and ids[0] == 128000 for ids in meta["input_ids"])
    ):
        raise ValueError("wrong sharding-only workload")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--prompts", action="store_true", help="only fetch tokenizer and create the local workload"
    )
    args = p.parse_args()
    stage_extra(args.folder, just_tokenizer=args.prompts)
    if args.prompts:
        (ROOT / "workloads/llama70.json").write_text(
            json.dumps(packet(args.folder), ensure_ascii=False) + "\n"
        )
