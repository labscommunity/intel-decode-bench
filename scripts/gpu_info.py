"""Read non-identifying OpenVINO GPU properties on an idle lab PC. No model is loaded."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "winov"))
from measure import stamp
from run import check_idle


def snapshot(device):
    check_idle()
    import openvino as ov

    core = ov.Core()
    fields = (
        "FULL_DEVICE_NAME",
        "DEVICE_ARCHITECTURE",
        "DEVICE_TYPE",
        "GPU_DEVICE_TOTAL_MEM_SIZE",
        "GPU_EXECUTION_UNITS_COUNT",
        "OPTIMIZATION_CAPABILITIES",
    )
    supported = set(core.get_property("GPU", "SUPPORTED_PROPERTIES"))
    result = dict(device=device, utc=stamp(), openvino=ov.__version__, properties={})
    for name in fields:
        if name in supported:
            result["properties"][name] = core.get_property("GPU", name)
    if not {"FULL_DEVICE_NAME", "GPU_DEVICE_TOTAL_MEM_SIZE"} <= set(result["properties"]):
        raise RuntimeError("GPU memory properties unavailable")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["alpha", "beta"])
    args = parser.parse_args()
    print(json.dumps(snapshot(args.device), indent=2, default=str))
