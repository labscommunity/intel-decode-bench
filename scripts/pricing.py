"""Upfront equipment scenarios for replicas of the two 32 GB Panther Lake PCs."""

from decimal import Decimal, ROUND_CEILING
import json

from analyze import HW, ROOT, csv_write, machine_name, require

PRICES = json.loads((ROOT / "config/prices.json").read_text())


def validate(prices):
    parts = sum(x["price_cents"] for x in prices["components"])
    (kit,) = (x for x in prices["components"] if "CT2K16G48C40S5" in x["part"])
    larger = parts - kit["price_cents"] + prices["ram_64gb"]["price_cents"]
    step = prices["round_up_usd"]
    require(prices["currency"] == "USD" and min(parts, step, prices["h100_usd"]) > 0, "invalid prices")
    require(
        (parts + 100 * step - 1) // (100 * step) * step == prices["ptl_32gb_usd"],
        "parts budget does not match",
    )
    require(
        (larger + 100 * step - 1) // (100 * step) * step == prices["ptl_64gb_usd"],
        "64 GB budget does not match",
    )


def cost_row(r, retained, pc_price, reference_price, track="primary"):
    """Use unrounded observed throughput. Charge for every whole PC required."""
    if not (0 < retained <= 100 and pc_price >= 0 and reference_price > 0):
        raise ValueError("invalid price or retention")
    pc = Decimal(str(r["pc_tps"]))
    target = Decimal(str(r["reference_tps"]))
    ratio = target * 100 / (pc * retained)
    n = int(ratio.to_integral_value(rounding=ROUND_CEILING))
    cost = n * pc_price
    delta = reference_price - cost
    return dict(
        device=r["device"],
        track=track,
        key=r["key"],
        model=r["model"],
        gpu=r["gpu"],
        streams_per_device=r["streams"],
        throughput_retained_pct=retained,
        pc_tps=r["pc_tps"],
        reference_tps=r["reference_tps"],
        pc_count=n,
        fleet_requests=n * r["streams"],
        pc_usd=pc_price,
        fleet_usd=cost,
        h100_usd=reference_price,
        savings_usd=delta,
        savings_pct=round(100 * delta / reference_price, 4),
        break_even_per_pc_usd=reference_price // n,
    )


def scenarios(study):
    validate(PRICES)
    selected = []
    for track, records in (("primary", study.estimates), ("higher_load", study.large_counts)):
        for r in records:
            if HW[r["device"]]["platform"] != "Panther Lake" or not r["reference_run"].startswith("h100-"):
                continue
            for pct in (100, 90):
                line = cost_row(r, pct, PRICES["ptl_32gb_usd"], PRICES["h100_usd"], track)
                if pct == 100:
                    require(line["pc_count"] == r["replicas"], "price used a different replica count")
                selected.append(line)
    return selected


def primary(study):
    return [
        r
        for r in scenarios(study)
        if r["track"] == "primary"
        and r["device"] == "alpha"
        and r["streams_per_device"] == 8
        and r["throughput_retained_pct"] == 100
    ]


def safe_rows(study):
    return [
        dict(machine=machine_name(r["device"]), **{k: v for k, v in r.items() if k != "device"})
        for r in scenarios(study)
    ]


def save(study):
    csv_write(ROOT / "derived/hardware-costs.csv", scenarios(study))
