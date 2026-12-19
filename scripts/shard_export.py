"""Export one or two stages from a pinned INT4 OpenVINO model using Cascadia's graph slicer.

This is an experimental export path for language-only IRs. It keeps attention,
dense and MoE operators inside their original decoder layers. The runtime is
the unmodified Cascadia v0.2.7 ov-runtime GPU worker on both machines.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

SLICER = "7f756905f728a8a14eea60ffbb30aa1382de0068ec7d77081745583de7efab06"
GEMMA_SLICER = "7b084bd7ca2cffb2492275e413ca221d6a658cd9f7ea283a958881446f0abeae"


def lower_sink_attention(graph, layers):
    """Expand the GPT-OSS attention operator per the OpenVINO opset13 spec.

    SDPATransposeFusion on B390 rejects six data arguments. Keep the learned
    per-head sink *inside* the softmax denominator and drop only its probability.
    Both the single-stage and two-stage exports take this path.
    """
    import openvino as ov
    from openvino import opset13 as op

    nodes = [n for n in graph.get_ordered_ops() if n.get_type_name() == "ScaledDotProductAttention"]
    if len(nodes) != layers:
        raise ValueError("expected one attention block per GPT-OSS layer")
    for node in nodes:
        if node.get_input_size() != 6 or node.get_attributes()["causal"]:
            raise ValueError("expected GPT-OSS additive mask, explicit scale and sink")
        q, k, v, mask, scale, sink = node.input_values()
        if (
            any(x.get_element_type() != ov.Type.f32 for x in (q, k, v, mask, scale, sink))
            or list(sink.get_shape()) != [1, 64, 1, 1]
            or any(x.get_partial_shape().rank.get_length() != 4 for x in (q, k, v, mask))
        ):
            raise ValueError("unexpected GPT-OSS attention dimensions or precision")
        logits = op.add(op.multiply(op.matmul(q, k, False, True), scale), mask)
        dims = op.gather(op.shape_of(logits), op.constant([0, 1, 2]), op.constant(0))
        bias = op.broadcast(sink, op.concat([dims, op.constant([1])], 0))
        weights = op.softmax(op.concat([logits, bias], -1), -1)
        real = op.slice(weights, op.constant([0]), op.constant([-1]), op.constant([1]), op.constant([3]))
        output = op.matmul(real, v, False, False)
        output.set_friendly_name(node.get_friendly_name())
        output.output(0).set_names(node.output(0).get_names())
        node.output(0).replace(output.output(0))
    graph.validate_nodes_and_infer_types()


def load_slicer(tools, gemma=False):
    path = tools / "gemma4_surgery" / ("gemma12.py" if gemma else "export_gemma4_text.py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != (GEMMA_SLICER if gemma else SLICER):
        raise ValueError("expected Cascadia v0.2.7 graph exporter")
    spec = importlib.util.spec_from_file_location("cascadia_exporter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gemma_control(source, destination, tools):
    """Use the same pipeline exporter as Gemma's two-PC run for one stage.

    The standard --total 1 shortcut writes a flat model for GenAI. ov-runtime
    needs the pipeline manifest, the decoder state map and last-token logits.
    """
    cutter = load_slicer(tools, gemma=True)
    destination.mkdir(exist_ok=False)
    text, _ = cutter.graft_text_frontend(str(source), tag_inputs_embeds=True)
    layers, hidden, shared, kv, dim = cutter.read_arch(str(source))
    if layers != 48 or shared:
        raise ValueError("unexpected Gemma architecture")
    cutter.slice_stages(
        text,
        str(source),
        str(destination),
        1,
        layers,
        hidden,
        shared,
        cutter.DEFAULT_LAYERNORM_SUFFIX,
        last_logits_only=True,
        skip_tokenizer_regen=True,
        num_kv_heads=kv,
        head_dim=dim,
    )


def export(source, destination, tools, split=None, whole=False):
    import openvino as ov

    cutter = load_slicer(tools)
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] not in ("qwen3_moe", "qwen3", "gpt_oss", "llama"):
        raise ValueError("expected a tested text-only INT4 export")
    xml = source / "openvino_model.xml"
    layers = config["num_hidden_layers"]
    hidden = config["hidden_size"]
    boundary = split if split is not None else layers // 2
    if not 0 < boundary < layers:
        raise ValueError("invalid layer boundary")
    if whole and split is not None:
        raise ValueError("whole graph cannot also specify a boundary")
    spans = [(0, layers)] if whole else [(0, boundary), (boundary, layers)]
    destination.mkdir(exist_ok=False)
    gpt_oss = config["model_type"] == "gpt_oss"
    version = "cascadia_text_ir_slice_1" + ("_explicit_sinks" if gpt_oss else "")
    pipeline = dict(
        model_id=source.name,
        num_stages=len(spans),
        num_layers=layers,
        hidden_size=hidden,
        export_version=version,
        arch=config["model_type"],
        last_logits_only=True,
        stages=[],
    )
    assigned = set()
    for rank, (start, end) in enumerate(spans):
        stage, owned, all_states = cutter.extract_stage(
            str(xml), start, end - 1, rank == 0, end == layers, cutter.DEFAULT_LAYERNORM_SUFFIX, True
        )
        if gpt_oss:
            lower_sink_attention(stage, end - start)
        inputs = [p.get_friendly_name() for p in stage.get_parameters()]
        required = {
            "attention_mask",
            "position_ids",
            "beam_idx",
            "input_ids" if rank == 0 else "hidden_states",
        }
        if set(inputs) != required or len(owned) != 2 * (end - start) or assigned.intersection(owned):
            raise ValueError(f"check stage {rank}: {inputs} and {len(owned)} KV states")
        assigned.update(owned)
        entry = dict(
            stage=rank,
            layer_start=start,
            layer_end=end,
            has_embed=rank == 0,
            has_head=end == layers,
            stateful=True,
            num_kv_heads=config["num_key_value_heads"],
            head_dim=config.get("head_dim", hidden // config["num_attention_heads"]),
            export_version=version,
            inputs=inputs,
            state_vars=owned,
        )
        folder = destination / f"stage_{rank}"
        folder.mkdir()
        ov.save_model(stage, str(folder / "openvino_model.xml"), compress_to_fp16=False)
        (folder / "stage_config.json").write_text(json.dumps(entry, indent=2) + "\n")
        pipeline["stages"].append(entry)
        print(rank, start, end, inputs, "states", len(owned), flush=True)
        del stage
    if set(all_states) != assigned or len(assigned) != 2 * layers:
        raise ValueError("expected one K and one V state per layer in exactly one partition")
    cutter.copy_aux(str(source), str(destination))
    cutter.copy_tokenizer_subdir(str(destination))
    (destination / "pipeline_config.json").write_text(json.dumps(pipeline, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tools", required=True, type=Path)
    parser.add_argument("--split", type=int)
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--gemma-unified", action="store_true")
    args = parser.parse_args()
    if args.gemma_unified:
        if not args.whole or args.split is not None:
            parser.error("use --gemma-unified with --whole only")
        gemma_control(args.source, args.destination, args.tools)
    else:
        export(args.source, args.destination, args.tools, args.split, args.whole)
