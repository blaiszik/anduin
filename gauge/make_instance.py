"""Generate instance.json. Kept for provenance; the committed instance.json is the one that counts.

    python -m gauge.make_instance > instance.json
"""
from __future__ import annotations

import json
import math
import random

SEED = 20261213

REACHES = {
    "anduin": {"parent": None, "joins_at_km": None, "length_km": 320.0},
    "entwash": {"parent": "anduin", "joins_at_km": 70.0, "length_km": 90.0},
    "limlight": {"parent": "anduin", "joins_at_km": 150.0, "length_km": 110.0},
    "silverlode": {"parent": "limlight", "joins_at_km": 50.0, "length_km": 45.0},
    "gladden": {"parent": "anduin", "joins_at_km": 210.0, "length_km": 70.0},
    "rushdown": {"parent": "anduin", "joins_at_km": 265.0, "length_km": 80.0},
}

REGIMES = [
    {"name": "low", "basin_var": 0.35, "basin_len_km": 30.0, "reach_var": 0.45, "reach_len_km": 18.0, "plume_len_km": 22.0},
    {"name": "normal", "basin_var": 0.60, "basin_len_km": 55.0, "reach_var": 0.40, "reach_len_km": 28.0, "plume_len_km": 60.0},
    {"name": "flood", "basin_var": 0.80, "basin_len_km": 80.0, "reach_var": 0.60, "reach_len_km": 32.0, "plume_len_km": 130.0},
]

# point sources: (reach, km, strength by regime)
SOURCES = [
    ("anduin", 288.0, {"low": 1.6, "normal": 0.7, "flood": 0.3}),
    ("rushdown", 52.0, {"low": 1.2, "normal": 0.9, "flood": 0.5}),
    ("gladden", 40.0, {"low": 0.4, "normal": 0.8, "flood": 1.4}),
    ("silverlode", 30.0, {"low": 2.0, "normal": 0.6, "flood": 0.2}),
    ("limlight", 88.0, {"low": 0.3, "normal": 0.5, "flood": 1.6}),
    ("entwash", 61.0, {"low": 0.9, "normal": 1.1, "flood": 0.9}),
    ("anduin", 118.0, {"low": 1.4, "normal": 0.5, "flood": 0.2}),
]

# what each regime cares about: (reach, km, width km, height) bumps on a base weight of 1
EMPHASIS = {
    # drinking-water intakes at towns
    "low": [("anduin", 25.0, 9.0, 7.0), ("anduin", 135.0, 8.0, 6.0), ("silverlode", 12.0, 7.0, 6.0), ("rushdown", 20.0, 8.0, 5.0), ("entwash", 30.0, 8.0, 4.0)],
    # habitat in the upper tributaries
    "normal": [("limlight", 90.0, 18.0, 5.0), ("gladden", 50.0, 14.0, 5.0), ("rushdown", 60.0, 14.0, 4.0), ("entwash", 75.0, 12.0, 4.0), ("anduin", 300.0, 15.0, 3.0)],
    # floodplain farms on the lower river
    "flood": [("anduin", 45.0, 30.0, 6.0), ("anduin", 100.0, 20.0, 4.0), ("entwash", 12.0, 12.0, 5.0), ("anduin", 185.0, 15.0, 3.0)],
}

GRADES = {
    # a cheap gauge is swamped in flood: noise variance is per regime
    "A": {"cost": 10.0, "noise_var": {"low": 0.01, "normal": 0.01, "flood": 0.02}},
    "B": {"cost": 5.0, "noise_var": {"low": 0.12, "normal": 0.12, "flood": 0.45}},
    "C": {"cost": 2.0, "noise_var": {"low": 0.60, "normal": 0.60, "flood": 6.00}},
}


def build() -> dict:
    rng = random.Random(SEED)

    sites = []
    for reach, spec in REACHES.items():
        length = spec["length_km"]
        km = rng.uniform(1.5, 5.0)
        while km < length - 1.0:
            # access gets dearer upstream and on side valleys; a few sites are cheap road crossings
            remote = km / length + (0.0 if reach == "anduin" else 0.35)
            access = min(4, max(0, int(round(remote * 3.2 + rng.uniform(-0.9, 0.9)))))
            if rng.random() < 0.15:
                access = 0
            sites.append({"reach": reach, "km": round(km, 1), "access_cost": float(access)})
            km += rng.choice([3.5, 4.5, 6.0, 7.5, 9.0, 11.0, 14.0]) + rng.uniform(-1.0, 1.0)
    for i, s in enumerate(sites):
        s["id"] = i

    targets = []
    for reach, spec in REACHES.items():
        km = 1.25
        while km < spec["length_km"]:
            weight = {}
            for regime, bumps in EMPHASIS.items():
                w = 1.0
                for b_reach, b_km, width, height in bumps:
                    if b_reach == reach:
                        w += height * math.exp(-0.5 * ((km - b_km) / width) ** 2)
                weight[regime] = round(w, 4)
            targets.append({"reach": reach, "km": km, "weight": weight})
            km += 2.5

    return {
        "name": "anduin-gauge-network",
        "version": 1,
        "seed": SEED,
        "budget": 66.0,
        "max_gauges": 14,
        "min_gap_km": 8.0,
        "relay_km": 55.0,
        "grades": GRADES,
        "reaches": REACHES,
        "regimes": REGIMES,
        "sources": [{"reach": r, "km": km, "strength": s} for r, km, s in SOURCES],
        "sites": sites,
        "targets": targets,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
