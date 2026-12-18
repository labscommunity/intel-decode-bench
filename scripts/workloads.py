"""Pair synthetic prompt text with verified OpenVINO and original source token IDs."""

import argparse
import hashlib
import json
from pathlib import Path

from measure import PREFILL, text
from stage import MODELS, ROOT, fetch

REFERENCE = json.loads((ROOT / "config/reference-models.json").read_text())
FOLDER = ROOT / "workloads"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


PAIR_KEYS = ("qwen14", "qwen30", "oss20")


def packet_key(key, chat=False, paired=False):
    if paired:
        if chat or key not in PAIR_KEYS:
            raise ValueError("unexpected paired workload")
        return key + "-pair"
    if chat and key != "qwen14":
        raise ValueError("unexpected chat control")
    return key + ("-chat" if chat else "")


def read(key, chat=False, paired=False):
    count = 16 if paired else 8
    packet = json.loads((FOLDER / (packet_key(key, chat, paired) + ".json")).read_text(encoding="utf-8"))
    cfg, ref = MODELS[key], REFERENCE[key]
    if not (
        packet["source"] == cfg["source"] == ref["repo"]
        and packet["source_revision"] == ref["revision"]
        and packet["ir_revision"] == cfg["revision"]
        and len(packet["prompts"]) == len(packet["input_ids"]) == count
        and len(set(packet["prompts"])) == count
        and all(
            len(ids) == PREFILL and all(type(t) is int and t >= 0 for t in ids)
            for ids in packet["input_ids"]
        )
        and packet["prompt_sha256"] == digest(packet["prompts"])
        and packet["input_ids_sha256"] == digest(packet["input_ids"])
    ):
        raise ValueError("workload identity or shape mismatch")
    if paired:
        primary = read(key)
        if any(packet[name][:8] != primary[name] for name in ("prompts", "input_ids")):
            raise ValueError("paired workload does not extend the primary prompts")
    return packet


def stage_tokenizer(folder, meta):
    for fname, spec in meta["files"].items():
        if fname not in {
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "special_tokens_map.json",
            "generation_config.json",
        } and not fname.startswith(("openvino_tokenizer", "openvino_detokenizer")):
            continue
        url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**meta) + fname
        fetch(folder / fname, url, spec)


def create(key, cache, chat=False, paired=False):
    import openvino_genai as gen
    import tokenizers

    cfg, ref = MODELS[key], REFERENCE[key]
    for kind, meta in [("ir", cfg), ("ref", ref)]:
        stage_tokenizer(cache / key / kind, meta)
    ov = gen.Tokenizer(cache / key / "ir")
    hf = tokenizers.Tokenizer.from_file(str(cache / key / "ref/tokenizer.json"))
    ir = tokenizers.Tokenizer.from_file(str(cache / key / "ir/tokenizer.json"))
    prompts = []
    values = []
    for i in range(16 if paired else 8):
        pad = 60
        for _ in range(8):
            prompt = text(i, pad, packet_key(key, chat))
            ids = ov.encode(prompt, add_special_tokens=True).input_ids.data[0].tolist()
            if len(ids) == PREFILL:
                break
            pad += PREFILL - len(ids)
        else:
            raise ValueError("prompt calibration failed")
        source = hf.encode(prompt, add_special_tokens=True).ids
        converted = ir.encode(prompt, add_special_tokens=True).ids
        if ids != source or ids != converted:
            raise ValueError("token ID disparity for " + key + " prompt " + str(i))
        prompts.append(prompt)
        values.append(ids)
    raw = ROOT / ("raw/chat-control" if chat else "raw")
    if paired:
        files = (ROOT / "raw/pairs").glob(key + "/prompts.json")
    else:
        files = raw.glob("*-" + key + "*/prompts.json")
    for file in files:
        if json.loads(file.read_text()) != prompts:
            raise ValueError("measured prompts disagree with tokenizer calibration in " + str(file))
    packet = dict(
        source=cfg["source"],
        source_revision=ref["revision"],
        ir_revision=cfg["revision"],
        openvino_genai=gen.__version__,
        tokenizers=tokenizers.__version__,
        prompt_sha256=digest(prompts),
        input_ids_sha256=digest(values),
        prompts=prompts,
        input_ids=values,
    )
    FOLDER.mkdir(exist_ok=True)
    # Single lines for individual prompt ID arrays, so diffs stay readable.
    body = json.dumps(packet, ensure_ascii=False, indent=2)
    split = body.index('  "input_ids": [')
    body = (
        body[:split]
        + '  "input_ids": [\n    '
        + ",\n    ".join(json.dumps(x) for x in values)
        + "\n  ]\n}\n"
    )
    (FOLDER / (packet_key(key, chat, paired) + ".json")).write_text(body, encoding="utf-8", newline="\n")
    check = read(key, chat, paired)
    print(key, len(check["input_ids"]), "matched prompt sequences", check["input_ids_sha256"][:16])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / ".work/toks")
    args = p.parse_args()
    for k in MODELS:
        create(k, args.cache)
    create("qwen14", args.cache, chat=True)
    for k in PAIR_KEYS:
        create(k, args.cache, paired=True)
