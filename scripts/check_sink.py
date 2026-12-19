"""Compare the original GPT-OSS attention to the B390-compatible expansion.

Used once on Panther Lake Machine 1 for the pinned Intel IR. This checks the
isolated numerical operation under prefill, sliding-window and decode masks.
It does not replace a model accuracy evaluation or collect throughput.
"""

import argparse
import json
from pathlib import Path

from shard_export import lower_sink_attention


def probe(path):
    import numpy as np
    import openvino as ov
    from openvino import opset13 as op

    core = ov.Core()
    original = core.read_model(str(path / "openvino_model.xml"))
    sdpa = next(n for n in original.get_ordered_ops() if n.get_type_name() == "ScaledDotProductAttention")
    params = []
    for i, name in enumerate(("q", "k", "v", "mask")):
        t = sdpa.input_value(i)
        p = op.parameter(t.get_partial_shape(), t.get_element_type(), name=name)
        params.append(p)
        sdpa.input(i).replace_source_output(p.output(0))
    model = ov.Model([sdpa.output(0)], params)
    oracle = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    updated = model.clone()
    lower_sink_attention(updated, 1)
    cpu = core.compile_model(updated, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    gpu = core.compile_model(updated, "GPU")
    rng = np.random.default_rng(20261219)
    rows = []
    for nq, nk, window in [(8, 8, 8), (39, 150, 128), (1, 513, 513), (1, 768, 128)]:
        inputs = [rng.normal(size=(1, 64, count, 64)).astype(np.float32) for count in (nq, nk, nk)]
        age = np.arange(nk - nq, nk)[:, None] - np.arange(nk)
        inputs.append(np.where((age >= 0) & (age < window), 0.0, -np.inf).astype(np.float32)[None, None])
        reference = oracle(inputs)[0]
        record = dict(query=nq, keys=nk, window=window)
        for name, impl, atol in (("cpu", cpu, 2e-5), ("gpu", gpu, 0.01)):
            out = impl(inputs)[0]
            if out.shape != reference.shape or not np.isfinite(out).all():
                raise ValueError("invalid attention output")
            record[name + "_max_abs"] = float(np.abs(reference - out).max())
            np.testing.assert_allclose(out, reference, atol=atol, rtol=0)
        rows.append(record)
    print(
        json.dumps(
            dict(
                openvino=ov.get_version(),
                gpu=core.get_property("GPU", "FULL_DEVICE_NAME"),
                seed=20261219,
                reference="CPU FP32 original six-input SDPA",
                checks=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    probe(parser.parse_args().source)
