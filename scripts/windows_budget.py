"""Read the current process's WDDM local budget while decoding on a single Intel iGPU.

Run in the private benchmark directory with the original beta-qwen35-ov prompts.
There are no registry writes. The short probes are excluded from the timed study.
"""

import ctypes as ct
import hashlib
import json
import platform
import sys
import winreg
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
import direct

U32 = ct.c_uint32
U64 = ct.c_uint64


class Adapter(ct.Structure):
    _fields_ = [("handle", U32), ("luid", U32 * 2), ("sources", U32), ("precise", U32)]


class AdapterList(ct.Structure):
    _fields_ = [("count", U32), ("adapters", ct.POINTER(Adapter))]


class Query(ct.Structure):
    _fields_ = [("handle", U32), ("kind", U32), ("data", ct.c_void_p), ("size", U32)]


class VideoMemory(ct.Structure):
    _fields_ = [
        ("process", ct.c_void_p),
        ("handle", U32),
        ("group", U32),
        ("budget", U64),
        ("usage", U64),
        ("reservation", U64),
        ("available", U64),
        ("index", U32),
    ]


def call(func, data):
    status = func(ct.byref(data))
    if status:
        raise OSError(f"{func.__name__} returned {status & 0xFFFFFFFF:#x}")


def adapter_info(gdi, handle, kind, result):
    query = Query(handle, kind, ct.addressof(result), ct.sizeof(result))
    call(gdi.D3DKMTQueryAdapterInfo, query)
    return result


def probe():
    direct.check_idle()
    path = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager"
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
        setting, kind = winreg.QueryValueEx(key, "SystemPartitionCommitLimitPercentage")
    if kind != winreg.REG_DWORD:
        raise ValueError("unexpected registry type")
    gdi = ct.WinDLL("gdi32")
    adapters = AdapterList()
    call(gdi.D3DKMTEnumAdapters2, adapters)
    items = (Adapter * adapters.count)()
    adapters.adapters = items
    call(gdi.D3DKMTEnumAdapters2, adapters)
    handles = []
    for item in items[: adapters.count]:
        flags = adapter_info(gdi, item.handle, 15, U32()).value
        if flags & 1 and not flags & 4:
            handles.append(item.handle)
    (handle,) = handles
    segments = adapter_info(gdi, handle, 3, (U64 * 3)())
    core = direct.ov.Core()
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000",
    ) as key:
        version, _ = winreg.QueryValueEx(key, "DriverVersion")
    document = dict(
        setting_percent=setting,
        os=platform.platform(),
        openvino=direct.ov.__version__,
        genai=direct.gen.__version__,
        device=core.get_property("GPU", "FULL_DEVICE_NAME"),
        driver=version,
        openvino_memory_bytes=core.get_property("GPU", "GPU_DEVICE_TOTAL_MEM_SIZE"),
        shared_segment_bytes=segments[2],
        samples=[],
    )

    def sample(phase, **fields):
        mem = VideoMemory(None, handle, 0)
        call(gdi.D3DKMTQueryVideoMemoryInfo, mem)
        document["samples"].append(
            dict(
                phase=phase,
                utc=direct.stamp(),
                budget_bytes=mem.budget,
                usage_bytes=mem.usage,
                free_mib=direct.memory_mb(),
                **fields,
            )
        )

    sample("idle")
    if "--idle" not in sys.argv:
        folder, _ = direct.stage("qwen35")
        original = direct.ROOT / "raw/beta-qwen35-ov/prompts.json"
        if not original.is_file():
            original = direct.ROOT / "raw/memory-control/beta-qwen35-ov/prompts.json"
        prompts = json.loads(original.read_text())
        document["revision"] = direct.MODELS["qwen35"]["revision"]
        document["prompts_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
        direct.check_idle()
        driver = direct.Driver(folder, 1)
        sample("loaded")
        for c in (1, 8):
            direct.check_idle()
            streams = driver.batch(prompts, list(range(c)), 32)
            if any(s["usage"]["prompt_tokens"] != 512 for s in streams):
                raise ValueError("unmatched input")
            sample(
                f"after_{c}",
                decode_tps=direct.metrics(streams)["decode_tps"],
                output_sha256=[s["output_sha256"] for s in streams],
            )
    print(json.dumps(document, indent=2))


if __name__ == "__main__":
    probe()
