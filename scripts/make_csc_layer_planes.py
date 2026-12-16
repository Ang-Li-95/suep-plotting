#!/usr/bin/env python
"""Build custom/csc_layer_planes.json: the 6 layer-plane z of every CSC chamber.

MDSNano stores no CSC layer number, but the rechit global z sits on the
chamber's layer planes (6 per chamber, 2.54 cm apart, 2.2 cm in ME1/1).  This
script histograms the rechit z of each chamber (``Chamber`` x ``IChamber``) in
1 mm bins over a set of files, merges neighbouring bins into planes and writes
each chamber's plane z (cm), sorted by |z|: entry 0 is layer 1, the plane
nearest the interaction point.  ``clustering._flat_depth_key`` reads it.

The planes are found separately for simulated hits and for ZeroBias hits
(``fromZeroBias``), whose geometry is the data alignment; the table holds the
pooled planes, and the largest simulated-vs-ZeroBias shift is printed.

    python scripts/make_csc_layer_planes.py -o custom/csc_layer_planes.json \\
        FILE [FILE ...]
"""

from __future__ import annotations

import argparse
import json
import time

import awkward as ak
import numpy as np
import uproot

# Neighbouring 1 mm z bins closer than this (mm) belong to one plane.
MERGE_MM = 3
N_LAYERS = 6
BRANCHES = ["cscRechits_Chamber", "cscRechits_IChamber", "cscRechits_Z"]


def _accumulate(paths, max_events):
    """{(chamber, ichamber, origin): {z_mm: hits}}; origin 0 = simulated, 1 = ZeroBias."""
    hist = {}
    for n, path in enumerate(paths):
        with uproot.open(path) as f:
            tree = f["Events"]
            branches = BRANCHES + (["cscRechits_fromZeroBias"]
                                   if "cscRechits_fromZeroBias" in tree else [])
            a = tree.arrays(branches, entry_stop=max_events)
        chamber = np.asarray(ak.flatten(a.cscRechits_Chamber), dtype=np.int64)
        ichamber = np.asarray(ak.flatten(a.cscRechits_IChamber), dtype=np.int64)
        z_mm = np.round(np.asarray(ak.flatten(a.cscRechits_Z), dtype=np.float64)
                        * 10).astype(np.int64)
        origin = (np.asarray(ak.flatten(a.cscRechits_fromZeroBias), dtype=np.int64)
                  if "cscRechits_fromZeroBias" in a.fields
                  else np.zeros(len(z_mm), dtype=np.int64))
        keys = np.stack([chamber, ichamber, origin, z_mm], axis=1)
        uniq, counts = np.unique(keys, axis=0, return_counts=True)
        for (c, i, o, z), k in zip(uniq.tolist(), counts.tolist()):
            per = hist.setdefault((c, i, o), {})
            per[z] = per.get(z, 0) + k
        print(f"  [{n + 1}/{len(paths)}] {len(a)} events, {len(z_mm)} hits  {path}",
              flush=True)
    return hist


def _planes(zhist: dict) -> list[tuple[float, int]]:
    """Merge 1 mm bins into planes: [(hit-weighted mean z in cm, hits)], by |z|."""
    zs = sorted(zhist)
    groups, current = [], [zs[0]]
    for z in zs[1:]:
        if z - current[-1] <= MERGE_MM:
            current.append(z)
        else:
            groups.append(current)
            current = [z]
    groups.append(current)
    out = []
    for g in groups:
        w = np.array([zhist[z] for z in g], dtype=np.float64)
        out.append((float(np.dot(g, w) / w.sum()) / 10.0, int(w.sum())))
    return sorted(out, key=lambda p: abs(p[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--max-events", type=int, default=None,
                    help="events read per file (default: all)")
    args = ap.parse_args()

    hist = _accumulate(args.files, args.max_events)
    chambers = sorted({(c, i) for c, i, _ in hist})
    table, bad, shifts = {}, [], []
    for c, i in chambers:
        pooled = {}
        for o in (0, 1):
            for z, k in hist.get((c, i, o), {}).items():
                pooled[z] = pooled.get(z, 0) + k
        planes = _planes(pooled)
        if len(planes) != N_LAYERS:
            bad.append((c, i, planes))
            continue
        table[f"{c}:{i}"] = [round(z, 2) for z, _ in planes]
        sim, zb = (hist.get((c, i, o)) for o in (0, 1))
        if sim and zb:
            ps, pz = _planes(sim), _planes(zb)
            if len(ps) == N_LAYERS and len(pz) == N_LAYERS:
                shifts.append(max(abs(a[0] - b[0]) for a, b in zip(ps, pz)))

    spacing = np.concatenate([np.diff(np.abs(v)) for v in table.values()])
    print(f"chambers with {N_LAYERS} planes: {len(table)}; without: {len(bad)}")
    for c, i, planes in bad:
        print(f"  {c}:{i}: {len(planes)} planes {[(round(z, 1), k) for z, k in planes]}")
    print(f"plane spacing (cm): min {spacing.min():.2f}, max {spacing.max():.2f}")
    if shifts:
        print(f"simulated vs ZeroBias plane shift over {len(shifts)} chambers: "
              f"median {np.median(shifts):.2f} cm, max {max(shifts):.2f} cm")
    record = {"description": "CSC layer-plane global z (cm) per Chamber:IChamber, "
                             "sorted by |z| (entry 0 = layer 1, nearest the IP); "
                             "made by scripts/make_csc_layer_planes.py",
              "made": time.strftime("%Y-%m-%d"),
              "files": args.files,
              "planes": table}
    with open(args.output, "w") as f:
        json.dump(record, f, indent=1)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
