"""Clustering of the muon-system rechits: DBSCAN or Cambridge/Aachen (fastjet).

``cluster_algorithm`` picks the per-event labelling (:func:`cluster_labels`):
DBSCAN in the eta-phi dR metric, or the Cambridge/Aachen algorithm of fastjet
as in CMSSW's ``RechitClusterProducer`` (each rechit a massless pseudojet at
its global position, so the CA distance is also dR in eta-phi).  Everything
built from the labels -- position, shape, time, truth match -- is the same
for both.

:func:`_cluster_system` turns one rechit collection into a jagged record array
of clusters (per-cluster shape/position/time/truth-match fields).  :func:`_cluster_merged` does the same for *several* collections
clustered together -- the RPC-merged configuration, where the barrel RPC
rechits join the DT ones and the endcap RPC rechits join the CSC ones, so that
an LLP shower crossing both systems becomes a single cluster.  The
``_flat_*_key`` helpers build the flat integer ids it counts hits over: the
depth segment ("layer"), the chamber-type code, and the layer plane read off
the quantized global z.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import awkward as ak
import numpy as np


# Which detector a merged cluster's hit came from (the ``source`` per-hit array
# and the per-cluster ``firstSystem`` field).
SOURCE_CODES = {"csc": 0, "dt": 1, "rpc": 2}

# Offsets added to the layer and chamber ids of the RPC component of a merge,
# so they cannot collide with the CSC or DT ids (all are small integers).
# RPC is never the primary system, so CSC and DT ids are never shifted.
_LAYER_KEY_STRIDE = 10 ** 12
_CHAMBER_CODE_STRIDE = 1000


def _flat_layer_key(rechits):
    """Flat int64 id of the finest depth segment ("layer") per system.

    CSC has no in-chamber layer branch in MDSNano, so its layer unit is the
    physical chamber; DT/RPC use the stored physical layer.  See
    :func:`_flat_zlayer_key` for the complementary global-z definition.
    """
    def flat(field):
        return np.asarray(ak.flatten(rechits[field]), dtype=np.int64)

    f = rechits.fields
    if "IChamber" in f:      # CSC: chamber type (+-11..42) x chamber number
        return (flat("Chamber") + 50) * 100 + flat("IChamber")
    if "SuperLayer" in f:    # DT: wheel/sector/station/superlayer/layer
        return ((((flat("Wheel") + 2) * 15 + flat("Sector")) * 5
                 + flat("Station")) * 20
                + (flat("SuperLayer") - 1) * 4 + flat("Layer"))
    # RPC: region/ring/sector/station/layer
    return (((((flat("Region") + 2) * 8 + flat("Ring") + 2) * 20
              + flat("Sector")) * 5 + flat("Station")) * 3 + flat("Layer"))


def _flat_chamber_code(rechits):
    """Flat int64 chamber-type code of every rechit, as ``station * 10 + ring``.

    Read off the innermost hit of a cluster this identifies where the cluster
    starts, which is what separates a genuine shower from a punch-through: a jet
    that leaks out of the calorimeter enters the muon system at its innermost
    chamber (ME1/1, ME1/2 for CSC), so a cluster whose first hit sits there is
    suspect.

    CSC stores the code directly as ``Chamber`` (signed for the two endcaps;
    the sign is dropped so both share a bin).  DT and RPC have no such branch,
    so the code is built from the station and the ring-like coordinate -- the
    wheel for DT, the ring for RPC -- in the same ``station * 10 + ring``
    layout.  RPC additionally offsets the endcap by 100, since a barrel and an
    endcap chamber can otherwise share a code.
    """
    def flat(field):
        return np.abs(np.asarray(ak.flatten(rechits[field]), dtype=np.int64))

    f = rechits.fields
    if "IChamber" in f:                                # CSC: ME<station>/<ring>
        return flat("Chamber")
    if "SuperLayer" in f:                              # DT: MB<station>/<|wheel|>
        return flat("Station") * 10 + flat("Wheel")
    return (flat("Station") * 10 + flat("Ring")        # RPC: RB/RE<station>/<ring>
            + 100 * flat("Region"))


def _flat_zlayer_key(rechits):
    """Flat int64 id of the layer plane from the global rechit z (1 mm bins).

    CSC layer planes are normal to the beam, so quantized global z identifies
    the in-chamber layer (6 discrete planes per chamber, 2.54 cm spacing,
    2.2 cm in ME1/1; 132 planes in total) -- finer than the chamber unit of
    :func:`_flat_layer_key`.  CAVEAT: the central MDSNano v2 background
    production stores ONE z value per chamber (in-chamber layer information
    is dropped), so the ``zLayer*`` cluster fields are only comparable
    between samples whose ntuples keep the true per-layer z (the private
    signal production does; a reprocessed background sample would).  Only
    meaningful for CSC -- for barrel systems z runs along the wires, not
    through the layers.
    """
    return np.round(
        np.asarray(ak.flatten(rechits.Z), dtype=np.float64) * 10.0
    ).astype(np.int64)


# The depth layers of the valley fields (see _flat_depth_key): CSC has 6
# layers per station, DT 12 (3 superlayers x 4 layers) in MB1-3 and 8 in MB4,
# which has no superlayer 2.  The layer-plane z of every CSC chamber come from
# a table made from the data by scripts/make_csc_layer_planes.py.
_CSC_LAYERS = 6
_DT_STATION_OFFSET = {1: 0, 2: 12, 3: 24, 4: 36}
_CSC_PLANES_FILE = Path(__file__).with_name("csc_layer_planes.json")
# A CSC hit further than this (cm) from every plane of its chamber gets no
# layer.  The planes are >= 2.2 cm apart.
_CSC_PLANE_TOLERANCE = 0.8


@functools.lru_cache(maxsize=None)
def _csc_plane_table():
    """``(keys, planes)``: sorted chamber keys ``Chamber * 100 + IChamber``
    and their (n, 6) layer-plane z (cm), layer 1 first."""
    table = json.loads(_CSC_PLANES_FILE.read_text())["planes"]
    items = sorted((int(c) * 100 + int(i), z)
                   for (c, i), z in ((k.split(":"), v) for k, v in table.items()))
    keys = np.array([k for k, _ in items], dtype=np.int64)
    planes = np.array([z for _, z in items], dtype=np.float64)
    return keys, planes


def _csc_layer(chamber, ichamber, z):
    """CSC layer 0-5 of each hit (0 nearest the IP), -1 if it fits no plane.

    The layer is the nearest of the chamber's planes in
    :func:`_csc_plane_table`; a hit of a chamber missing from the table, or
    further than :data:`_CSC_PLANE_TOLERANCE` from every plane, gets -1.
    """
    keys, planes = _csc_plane_table()
    key = chamber * 100 + ichamber
    row = np.clip(np.searchsorted(keys, key), 0, len(keys) - 1)
    known = keys[row] == key
    dist = np.abs(planes[row] - z[:, None])
    layer = dist.argmin(axis=1)
    near = dist[np.arange(len(z)), layer] <= _CSC_PLANE_TOLERANCE
    return np.where(known & near, layer, -1)


def _flat_depth_key(rechits):
    """Flat int64 depth layer of every hit, counted from the inside; -1 if none.

    One chain of physical layers through the stations, in depth order, which
    the valley fields read as the cluster's longitudinal profile (see
    :func:`_valleys`).  Hits of different chambers at the same (station,
    layer) share a value.

    * CSC: ``(station - 1) * 6 + layer``, 0-23; the layer is read off the
      rechit z with :func:`_csc_layer` (MDSNano has no CSC layer branch).
    * DT: 0-43; MB1-3 give 12 layers each, superlayer 1, 2, 3 x layer 1-4 in
      order of radius, and MB4 8 (superlayers 1 and 3).
    * RPC: -1, no depth profile.
    """
    def flat(field):
        return np.asarray(ak.flatten(rechits[field]), dtype=np.int64)

    f = rechits.fields
    if "IChamber" in f:
        z = np.asarray(ak.flatten(rechits.Z), dtype=np.float64)
        layer = _csc_layer(flat("Chamber"), flat("IChamber"), z)
        depth = (np.abs(flat("Station")) - 1) * _CSC_LAYERS + layer
        return np.where(layer >= 0, depth, -1)
    if "SuperLayer" in f:
        station, superlayer = flat("Station"), flat("SuperLayer")
        slot = (superlayer - 1) * 4 + flat("Layer") - 1
        # MB4 has no superlayer 2: its superlayer 3 follows superlayer 1.
        slot = np.where((station == 4) & (superlayer == 3), slot - 4, slot)
        offset = np.select([station == s for s in _DT_STATION_OFFSET],
                           list(_DT_STATION_OFFSET.values()), -1)
        return np.where(offset >= 0, offset + slot, -1)
    return np.full(len(ak.flatten(rechits.Eta)), -1, dtype=np.int64)


def _flat_hits(rechits, timefield, system):
    """Materialize one rechit collection as flat numpy arrays.

    Per-event awkward indexing is slow, so every branch the clustering needs is
    flattened once per chunk and events are then processed as offset slices.
    The returned dict is what :func:`_merge_hits` concatenates and
    :func:`_cluster_hits` clusters; ``system`` is the key of
    :data:`SOURCE_CODES` this collection belongs to.
    """
    counts = np.asarray(ak.num(rechits.Eta))
    n = int(counts.sum())

    def flat(field, dtype=np.float64):
        return np.asarray(ak.flatten(rechits[field]), dtype=dtype)

    xs, ys, zs = flat("X"), flat("Y"), flat("Z")
    fields = rechits.fields
    has_truth = "llpIdx" in fields
    return {
        "counts": counts,
        "eta": flat("Eta"),
        "phi": flat("Phi"),
        "x": xs,
        "y": ys,
        "z": zs,
        # Distance to the nominal interaction point, to pick a cluster's
        # first hit.
        "dist": np.sqrt(xs ** 2 + ys ** 2 + zs ** 2),
        "station": np.asarray(ak.flatten(rechits.Station)),
        "layerkey": _flat_layer_key(rechits),
        "zlayerkey": _flat_zlayer_key(rechits),
        "depth": _flat_depth_key(rechits),
        "chamber": _flat_chamber_code(rechits),
        "llpidx": (np.asarray(ak.flatten(rechits.llpIdx)) if has_truth
                   else np.full(n, -1, dtype=np.int64)),
        "system": system,
        "code": SOURCE_CODES[system],
        "source": np.full(n, SOURCE_CODES[system], dtype=np.int64),
        "time": (flat(timefield) if timefield is not None
                 else np.full(n, np.nan)),
        # CSC anode (wire) time, the second half of the CMSSW cluster time.
        # NaN if the ntuple lacks the branch, which leaves the CMSSW ``time``
        # and the wire fields NaN rather than quietly falling back to Tpeak.
        "twire": (flat("Twire") if system == "csc" and "Twire" in fields
                  else np.full(n, np.nan)),
        # RPC-only timing extras; NaN everywhere else, so the merged arrays
        # have one dtype and the RPC-time estimate below just masks on source.
        "timeError": (flat("TimeError") if "TimeError" in fields
                      else np.full(n, np.nan)),
        "bx": (flat("Bx") if "Bx" in fields else np.full(n, np.nan)),
        "has_time": timefield is not None,
        # Only CSC rechits have a wire time; see _hit_time.
        "has_wire": system == "csc",
        "has_truth": has_truth,
    }


# Per-hit arrays of _flat_hits that _merge_hits concatenates (the rest are
# scalars or the per-event counts).
_HIT_ARRAYS = ("eta", "phi", "x", "y", "z", "dist", "station", "layerkey",
               "zlayerkey", "depth", "chamber", "llpidx", "source", "time",
               "twire", "timeError", "bx")


def _merge_hits(components):
    """Interleave several :func:`_flat_hits` dicts into one, event by event.

    The clustering runs on per-event slices of flat arrays, so the merged
    arrays are ordered by event first and by source collection second.  The
    layer and chamber ids of the RPC component are offset
    (:data:`_LAYER_KEY_STRIDE`, :data:`_CHAMBER_CODE_STRIDE`) so two systems
    cannot share an id; CSC and DT keep theirs.  A single component is
    returned as-is.
    """
    if len(components) == 1:
        return components[0]

    # One offset per component, so a collision would silently merge two
    # physically different chambers into one id.
    shifts = [int(c["code"] == SOURCE_CODES["rpc"]) for c in components]
    if len(set(shifts)) != len(shifts):
        raise ValueError(
            "clustering: cannot merge " + ", ".join(c["system"] for c in components)
            + " -- the id offsets separate RPC from the system it is merged "
              "into, so at most one non-RPC component can go in")

    counts = np.sum([c["counts"] for c in components], axis=0)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    total = int(counts.sum())

    merged = {name: np.empty(total, dtype=np.result_type(
        *[c[name].dtype for c in components])) for name in _HIT_ARRAYS}

    # Running per-event write position: component k starts after the hits of
    # components 0..k-1 in the same event.
    start = offsets[:-1].copy()
    # Where each component's hits went, so per-hit results (the cluster
    # labels) can be handed back to the collection they came from.
    dests = []
    for shift, comp in zip(shifts, components):
        c_counts = comp["counts"]
        c_offsets = np.concatenate([[0], np.cumsum(c_counts)])
        rank = np.arange(int(c_counts.sum())) - np.repeat(c_offsets[:-1], c_counts)
        dest = np.repeat(start, c_counts) + rank
        dests.append(dest)
        for name in _HIT_ARRAYS:
            values = comp[name]
            if name in ("layerkey", "zlayerkey"):
                values = values + shift * _LAYER_KEY_STRIDE
            elif name == "chamber":
                values = values + shift * _CHAMBER_CODE_STRIDE
            merged[name][dest] = values
        start = start + c_counts

    merged["counts"] = counts
    merged["component_dest"] = dests
    merged["system"] = components[0]["system"]
    merged["code"] = components[0]["code"]
    # The merged collection has a time if its *primary* (first) component does:
    # that is the field the historical ``time`` means -- CSC Tpeak.  The RPC
    # hits are dated separately, by the rpcBx* fields.
    merged["has_time"] = components[0]["has_time"]
    merged["has_wire"] = components[0]["has_wire"]
    merged["has_truth"] = all(c["has_truth"] for c in components)
    return merged


# The RPC fields a cluster carries, in both rpc_mode: merge and rpc_mode: match
# -- the same names and the same meanings, so one config set plots either.
RPC_CLUSTER_FIELDS = ("firstSystem", "nRPCHits", "nRPCHitsBx0", "rpcHitFrac",
                      "rpcBx", "rpcBxMedian", "rpcBxSpread", "rpcOutOfTimeFrac")


def _match_rpc(clusters, rpc, eps, system):
    """Attach the RPC timing of the rechits *near* each cluster (rpc_mode: match).

    The clustering stays the single-system one; the RPC rechits are associated
    to the finished clusters afterwards: every hit within *eps* in dR of a
    cluster centroid, assigned to its nearest cluster so no hit dates two
    showers.  RPC therefore adds nothing to the clustering.

    The fields are :data:`RPC_CLUSTER_FIELDS`, as for a merged cluster.
    ``rpcHitFrac`` is the RPC share of the hits in both modes: n / (size + n)
    here, since the RPC hits are not part of ``size``.  ``firstSystem`` is
    always the primary system.  Why match rather than merge:
    docs/design-notes.md.
    """
    hits = _flat_hits(rpc, "Time", "rpc")
    code = SOURCE_CODES[system]

    nclu = np.asarray(ak.num(clusters.eta))
    clu_off = np.concatenate([[0], np.cumsum(nclu)])
    ceta = np.asarray(ak.flatten(clusters.eta), dtype=np.float64)
    cphi = np.asarray(ak.flatten(clusters.phi), dtype=np.float64)
    csize = np.asarray(ak.flatten(clusters.size), dtype=np.float64)
    hit_off = np.concatenate([[0], np.cumsum(hits["counts"])])

    out = {f: [] for f in RPC_CLUSTER_FIELDS}
    empty = np.zeros(0, dtype=np.float64)
    for i in range(len(nclu)):
        c = slice(int(clu_off[i]), int(clu_off[i + 1]))
        if c.start == c.stop:
            continue
        h = slice(int(hit_off[i]), int(hit_off[i + 1]))
        ce, cp = ceta[c], cphi[c]
        owner = None
        if h.stop > h.start:
            deta = hits["eta"][h][None, :] - ce[:, None]
            dphi = hits["phi"][h][None, :] - cp[:, None]
            dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
            dr = np.sqrt(deta ** 2 + dphi ** 2)
            # Nearest cluster wins, so a hit between two clusters dates one.
            nearest = dr.argmin(axis=0)
            owner = np.where(dr.min(axis=0) < eps, nearest, -1)
        for j in range(c.stop - c.start):
            m = owner == j if owner is not None else np.zeros(0, dtype=bool)
            n = int(m.sum())
            bx = hits["bx"][h][m] if n else empty
            out["firstSystem"].append(code)
            out["nRPCHits"].append(n)
            out["nRPCHitsBx0"].append(int(np.count_nonzero(bx == 0)))
            out["rpcHitFrac"].append(float(n / (csize[c][j] + n)) if n else 0.0)
            for f, v in _rpc_time(bx).items():
                out[f].append(v)

    ints = {"firstSystem", "nRPCHits", "nRPCHitsBx0"}
    for f in RPC_CLUSTER_FIELDS:
        values = np.asarray(out[f], dtype=np.int64 if f in ints else np.float64)
        clusters = ak.with_field(clusters, ak.unflatten(values, nclu), f)
    return clusters


def _rpc_time(bx):
    """Timing of one cluster's RPC hits, from the bunch crossing.

    Mean / median / RMS in BX units (multiply by 25 ns for a time), plus
    ``rpcOutOfTimeFrac``, the fraction of the hits outside the in-time BX.
    The rechit ``Time`` is not used: no MDSNano production fills it (see
    docs/derived-columns.md).  NaN throughout for a cluster with no RPC hit.
    """
    fields = ("rpcBx", "rpcBxMedian", "rpcBxSpread", "rpcOutOfTimeFrac")
    out = dict.fromkeys(fields, np.nan)

    good_bx = bx[np.isfinite(bx)]
    if len(good_bx):
        out["rpcBx"] = float(good_bx.mean())
        out["rpcBxMedian"] = float(np.median(good_bx))
        out["rpcBxSpread"] = float(good_bx.std())
        out["rpcOutOfTimeFrac"] = float((good_bx != 0).mean())
    return out


def dbscan_labels(eta, phi, eps, min_samples):
    """DBSCAN labels of one event's rechits (-1 = noise), in the eta-phi dR metric.

    Reached through :func:`cluster_labels` (``cluster_algorithm: dbscan``).
    The distance matrix is precomputed to handle the phi
    wrap-around (see docs/known-issues.md for its memory cost).
    """
    from sklearn.cluster import DBSCAN

    if len(eta) < min_samples:
        return np.full(len(eta), -1, dtype=np.int64)
    dphi = phi[:, None] - phi[None, :]
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    dmat = np.sqrt((eta[:, None] - eta[None, :]) ** 2 + dphi ** 2)
    return DBSCAN(eps=eps, min_samples=min_samples,
                  metric="precomputed").fit_predict(dmat)


def ca_labels(x, y, z, r_param, min_size):
    """Cambridge/Aachen labels of one event's rechits (-1 = not in a kept cluster).

    The clustering of CMSSW's ``RechitClusterProducer`` (the ca4CSC/DT
    rechit clusters): each rechit is a massless pseudojet (x, y, z, |r|), so
    its rapidity is its pseudorapidity and the CA distance is dR in eta-phi
    (phi wrap-around included).  Every inclusive jet (no pT cut) is a
    candidate; those with fewer than *min_size* rechits are dropped, like
    CMSSW's ``nRechitMin``.  Clusters are numbered by size, largest first
    (ties: lowest hit index first), so the labels do not depend on fastjet's
    jet order.
    """
    import fastjet

    labels = np.full(len(x), -1, dtype=np.int64)
    if len(x) < min_size:
        return labels
    hits = ak.zip({"px": x, "py": y, "pz": z,
                   "E": np.sqrt(x ** 2 + y ** 2 + z ** 2)})
    sequence = fastjet.ClusterSequence(
        hits, fastjet.JetDefinition(fastjet.cambridge_algorithm, r_param))
    members = [np.asarray(m, dtype=np.int64)
               for m in sequence.constituent_index(0.0).to_list()]
    kept = sorted((m for m in members if len(m) >= min_size),
                  key=lambda m: (-len(m), m.min()))
    for k, m in enumerate(kept):
        labels[m] = k
    return labels


def cluster_labels(hits, eps, min_samples, algorithm):
    """Per-event cluster labels with the configured algorithm (-1 = unclustered).

    *hits* holds one event's flat ``eta``/``phi``/``x``/``y``/``z`` arrays.
    For ``dbscan``, *eps* / *min_samples* are the DBSCAN radius and core
    density; for ``ca`` the jet radius R and the minimum cluster size.  Used
    by :func:`_cluster_hits` and scripts/event_display.py, so the display
    shows exactly the analysis's clusters.
    """
    if algorithm == "dbscan":
        return dbscan_labels(hits["eta"], hits["phi"], eps, min_samples)
    if algorithm == "ca":
        return ca_labels(hits["x"], hits["y"], hits["z"], eps, min_samples)
    raise ValueError(f"unknown cluster_algorithm {algorithm!r}")


# ── the fields of one cluster ──────────────────────────────────────
# Each function takes the arrays of one cluster's hits and returns the fields
# it computes; _cluster_hits puts them together.  The names below are the
# record's fields, in order.

_POSITION_FIELDS = ("size", "eta", "phi", "x", "y", "z", "r", "etaSpread",
                    "phiSpread", "rSpread", "zSpread")
_STATION_FIELDS = ("nStation", "stationSpan", "avgStation", "maxStationFrac")
_DEPTH_FIELDS = ("nEmptyLayer", "valleyDepth", "valleyArea", "valleySignif")
_STATION_VALLEY_FIELDS = ("nEmptyStation", "stationValleyDepth", "stationValleyArea",
                          "stationValleySignif")
_FIRST_HIT_FIELDS = ("firstChamber", "firstStation")
_INNER_FIELDS = ("station1Frac", "chamber11Frac", "chamber12Frac")
_TRUTH_FIELDS = ("nMatchedHits", "matchedLLPIdx", "matched", "nMatchedLLP", "hasTruth")
# Quantile widths of the hit times: field -> (lower, upper) percentile.
_TIME_WIDTHS = {"timeWidth90_10": (10, 90), "timeWidth84_16": (16, 84),
                "timeWidth75_25": (25, 75)}
# Asymmetric in-time windows [lo, hi] ns: field -> window.  A hit is out of
# time outside the closed window.  Unlike ootHitFrac (+-oot_time_cut) these
# are fixed, so their histograms are comparable across sets.
_OOT_WINDOWS = {"ootHitFracM5To25": (-5.0, 25.0), "ootHitFracM5To40": (-5.0, 40.0)}
# The spread-type fields of one time definition; the strip (Tpeak) family has
# no suffix, the wire (Twire) one "Wire", the CMSSW (Tpeak+Twire)/2 one "Comb".
_SPREAD_FIELDS = ("timeSpread", "ootHitFrac", "timeRange", *_TIME_WIDTHS,
                  *_OOT_WINDOWS)
_TIME_SUFFIXES = {"strip": "", "wire": "Wire", "comb": "Comb"}
_TIME_FIELDS = ("time", "timeStrip", "timeWire",
                "timeWireMinusStrip", "timeWireMinusStripSpread",
                *(f + sfx for sfx in _TIME_SUFFIXES.values() for f in _SPREAD_FIELDS))

# Fields that are not float64.
_FIELD_DTYPES = {
    "size": np.int64, "nStation": np.int64, "stationSpan": np.int64,
    "nLayer": np.int64, "nZLayer": np.int64, "nEmptyLayer": np.int64,
    "nEmptyStation": np.int64,
    "nMatchedHits": np.int64,
    "firstChamber": np.int64, "firstStation": np.int64,
    "matchedLLPIdx": np.int64, "matched": np.bool_,
    "nMatchedLLP": np.int64, "hasTruth": np.bool_,
    "firstSystem": np.int64, "nRPCHits": np.int64, "nRPCHitsBx0": np.int64,
}


def _unit_fields(unit: str) -> tuple:
    """Field names of :func:`_hits_per_unit` for ``Layer`` or ``ZLayer``."""
    low = unit[0].lower() + unit[1:]
    return (f"n{unit}", f"{low}HitsMean", f"{low}HitsRMS", f"{low}HitsRelRMS",
            f"max{unit}Frac")


def _cluster_fields(has_time: bool, merged: bool) -> list:
    """The per-cluster scalar fields, in the order of the cluster record."""
    fields = [*_POSITION_FIELDS, *_STATION_FIELDS, *_unit_fields("Layer"),
              *_unit_fields("ZLayer"), *_DEPTH_FIELDS, *_STATION_VALLEY_FIELDS,
              *_FIRST_HIT_FIELDS, *_INNER_FIELDS, *_TRUTH_FIELDS]
    if has_time:
        fields += _TIME_FIELDS
    if merged:
        fields += RPC_CLUSTER_FIELDS
    return fields


def _position(eta, phi, x, y, z) -> dict:
    """Size, centroid and spread of a cluster.

    The centroid is the mean hit position (x, y, z), and ``eta`` / ``phi`` are
    the direction of that point, as in CMSSW's ``RechitClusterProducer``.
    phi therefore needs no special care at +-pi.  ``etaSpread`` /
    ``phiSpread`` are the RMS of the hits' eta / (wrapped) phi about that
    centroid direction.
    """
    mx, my, mz = x.mean(), y.mean(), z.mean()
    rho = np.hypot(mx, my)
    with np.errstate(divide="ignore"):
        ceta = np.arcsinh(mz / rho)
    cphi = np.arctan2(my, mx)
    dphi = (phi - cphi + np.pi) % (2 * np.pi) - np.pi
    return {
        "size": len(eta),
        "eta": float(ceta),
        "phi": float(cphi),
        "x": float(mx),
        "y": float(my),
        "z": float(mz),
        "r": float(rho),
        "etaSpread": float(np.sqrt(np.mean((eta - ceta) ** 2))),
        "phiSpread": float(np.sqrt(np.mean(dphi ** 2))),
        "rSpread": float(np.hypot(x, y).std()),
        "zSpread": float(z.std()),
    }


def _stations(station) -> dict:
    """Hit multiplicity across stations.

    A shower is contained in one station, a punch-through muon crosses several.
    """
    st = np.abs(station)
    _, counts = np.unique(st, return_counts=True)
    return {
        "nStation": len(counts),
        "stationSpan": int(st.max() - st.min()),
        "avgStation": float(st.mean()),
        "maxStationFrac": float(counts.max() / counts.sum()),
    }


def _inner_chambers(station, chamber) -> dict:
    """Fraction of the hits in station 1 and in its two innermost chambers.

    The chamber codes of :func:`_flat_chamber_code`: 11 / 12 are ME1/1 / ME1/2
    for CSC and MB1 at |wheel| 1 / 2 for DT.  Takes the cluster's own-system
    hits only (a merged cluster's RPC hits are left out), so the fractions are
    of the CSC or DT hits.  A merged cluster of RPC hits alone has none: NaN,
    as for the RPC timing of a cluster without RPC hits.
    """
    n = len(station)
    if n == 0:
        return dict.fromkeys(_INNER_FIELDS, float("nan"))
    return {"station1Frac": float(np.count_nonzero(np.abs(station) == 1) / n),
            "chamber11Frac": float(np.count_nonzero(chamber == 11) / n),
            "chamber12Frac": float(np.count_nonzero(chamber == 12) / n)}


def _hits_per_unit(keys, unit: str) -> dict:
    """How the hits spread over depth units: moments of the hits-per-unit count.

    A muon leaves about one hit per layer (uniform), a shower a strongly
    varying number ("fuzziness").  *unit* is ``Layer`` (the ids of
    :func:`_flat_layer_key`) or ``ZLayer`` (the layer plane from quantized
    global z, see :func:`_flat_zlayer_key` for its caveat).
    """
    _, counts = np.unique(keys, return_counts=True)
    mean = float(counts.mean())
    names = _unit_fields(unit)
    return dict(zip(names, (len(counts), mean, float(counts.std()),
                            float(counts.std()) / mean,
                            float(counts.max() / counts.sum()))))


def _valleys(depth, fields) -> dict:
    """Gaps and valleys in the cluster's hits-per-unit profile along depth.

    *depth* is each hit's depth unit, counted from the inside (-1 hits are
    left out): the layer (:func:`_flat_depth_key`, *fields* =
    :data:`_DEPTH_FIELDS`) or the station (:data:`_STATION_VALLEY_FIELDS`).
    Over the units from the first to the last occupied one, with n_i hits in
    unit i and N in all, L_i / R_i are the running maxima of n from the
    inside / outside and min(L_i, R_i) is the level the profile would have
    without a dip.  The four *fields* are, in order,

    * the number of units with no hit between the first and last occupied one;
    * the valley depth (V): max_i (min(L_i, R_i) - n_i) / max_i n_i;
    * the valley area (A): sum_i (min(L_i, R_i) - n_i) / N;
    * the significance (S): max_i (min(L_i, R_i) - n_i) / sqrt(min(L_i, R_i)),
      the deficit in units of its Poisson error.  The first and last units
      are occupied, so min(L_i, R_i) >= 1 throughout.

    V and A are those of the normalised profile f = n / N, as computed by
    ``valley(f)`` in docs/derived-columns.md.  A cluster without a depth (for
    the layers, RPC hits only) gets -1 and NaN.
    """
    d = depth[depth >= 0]
    if not len(d):
        return dict(zip(fields, (-1, np.nan, np.nan, np.nan)))
    n = np.bincount(d - d.min()).astype(np.float64)
    level = np.minimum(np.maximum.accumulate(n),
                       np.maximum.accumulate(n[::-1])[::-1])
    deficit = level - n
    return dict(zip(fields, (int(np.count_nonzero(n == 0)),
                             float(deficit.max() / n.max()),
                             float(deficit.sum() / n.sum()),
                             float((deficit / np.sqrt(level)).max()))))


def _first_hit(dist, chamber, station) -> tuple[dict, int]:
    """Where the cluster starts: its hit closest to the interaction point.

    A punch-through begins at an innermost chamber.  Also returns that hit's
    index within the cluster.
    """
    first = int(np.argmin(dist))
    return {"firstChamber": int(chamber[first]),
            "firstStation": int(abs(station[first]))}, first


_NO_LLP = np.zeros(0, dtype=np.int64)


def _truth_match(llpidx, match_min_hits: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """Which LLPs the cluster's hits come from.

    The scalar fields name the dominant LLP (``matchedLLPIdx``, -1 unless it
    clears *match_min_hits*) and how many distinct LLPs clear the threshold
    (``nMatchedLLP``): a cluster can overlap more than one LLP's shower.

    Also returns *which* LLPs clear it and their hit counts.  The dominant one
    alone would make a second LLP whose shower landed in the same cluster look
    unreconstructed even though its hits are right there.
    """
    idx = llpidx[llpidx >= 0]
    if len(idx):
        uniq, counts = np.unique(idx, return_counts=True)
        best, nbest = int(uniq[counts.argmax()]), int(counts.max())
        clears = counts >= match_min_hits
        n_clearing = int(clears.sum())
        all_idx = uniq[clears].astype(np.int64)
        all_hits = counts[clears].astype(np.int64)
    else:
        best, nbest, n_clearing = -1, 0, 0
        all_idx = all_hits = _NO_LLP
    matched = nbest >= match_min_hits
    return {"nMatchedHits": nbest,
            "matchedLLPIdx": best if matched else -1,
            "matched": matched,
            "nMatchedLLP": n_clearing}, all_idx, all_hits


def _spread(t, oot_cut: float, suffix: str) -> dict:
    """Spread and out-of-time fractions of one set of hit times (NaN if empty).

    The spread separates a real shower (every hit from the same particle, so
    one time) from a cluster built out of unrelated in-time and out-of-time
    hits; ``ootHitFrac`` says how much of it sits outside +-*oot_cut*.
    ``timeRange`` (max - min) and the ``timeWidth*`` quantile widths are
    spreads less (or, for the range, more) sensitive to a few stray hits than
    the RMS; the ``ootHitFracM5To*`` fields are the out-of-time fraction for
    the asymmetric windows of ``_OOT_WINDOWS``.  *suffix* names the family.
    """
    t = t[np.isfinite(t)]
    if not len(t):
        return {f + suffix: np.nan for f in _SPREAD_FIELDS}
    out = {"timeSpread": float(t.std()),
           "ootHitFrac": float((np.abs(t) > oot_cut).mean()),
           "timeRange": float(t.max() - t.min())}
    for field, (lo, hi) in _TIME_WIDTHS.items():
        q_lo, q_hi = np.percentile(t, [lo, hi])
        out[field] = float(q_hi - q_lo)
    for field, (lo, hi) in _OOT_WINDOWS.items():
        out[field] = float(((t < lo) | (t > hi)).mean())
    return {f + suffix: v for f, v in out.items()}


def _mean(t) -> float:
    t = t[np.isfinite(t)]
    return float(t.mean()) if len(t) else np.nan


def _hit_time(strip, wire, oot_cut: float, has_wire: bool) -> dict:
    """The cluster times from its rechits' strip (Tpeak) and wire (Twire) times.

    ``time`` is the CMSSW cluster time, the mean over hits of
    (Tpeak + Twire)/2 (``RechitClusterProducer``); ``timeStrip`` / ``timeWire``
    are the means of each alone.  ``timeSpread`` (strip family) equals the
    CMSSW ``timeSpread``: the RMS of Tpeak about its mean.  The "Wire" and
    "Comb" families are the same spreads of Twire and of (Tpeak + Twire)/2;
    ``timeWireMinusStrip(Spread)`` the mean and RMS of Twire - Tpeak per hit.

    A system without a wire readout (RPC, *has_wire* False) has one time: it
    is ``time`` and ``timeStrip``, and the wire and combined fields are NaN.
    A hit missing a time is left out of every quantity that needs it.
    """
    comb = (strip + wire) / 2
    diff = wire - strip
    out = {"time": _mean(comb) if has_wire else _mean(strip),
           "timeStrip": _mean(strip),
           "timeWire": _mean(wire),
           "timeWireMinusStrip": _mean(diff)}
    d = diff[np.isfinite(diff)]
    out["timeWireMinusStripSpread"] = float(d.std()) if len(d) else np.nan
    for name, t in (("strip", strip), ("wire", wire), ("comb", comb)):
        out.update(_spread(t, oot_cut, _TIME_SUFFIXES[name]))
    return out


def _rpc_content(source, bx, first: int) -> dict:
    """The RPC hits a merged cluster picked up (:data:`RPC_CLUSTER_FIELDS`)."""
    is_rpc = source == SOURCE_CODES["rpc"]
    rpc_bx = bx[is_rpc]
    return {"firstSystem": int(source[first]),
            "nRPCHits": int(is_rpc.sum()),
            "nRPCHitsBx0": int(np.count_nonzero(rpc_bx == 0)),
            "rpcHitFrac": float(is_rpc.sum() / len(source)),
            **_rpc_time(rpc_bx)}


def _one_cluster(c: dict, has_truth: bool, has_time: bool, has_wire: bool,
                 merged: bool, primary_code: int, settings) -> tuple[dict, np.ndarray, np.ndarray]:
    """Every field of one cluster, from the arrays *c* of its hits."""
    row = _position(c["eta"], c["phi"], c["x"], c["y"], c["z"])
    row.update(_stations(c["station"]))
    row.update(_hits_per_unit(c["layerkey"], "Layer"))
    row.update(_hits_per_unit(c["zlayerkey"], "ZLayer"))
    # RPC hits have depth -1, so a merged cluster's profile is its own system's.
    row.update(_valleys(c["depth"], _DEPTH_FIELDS))
    first_hit, first = _first_hit(c["dist"], c["chamber"], c["station"])
    row.update(first_hit)
    own = c["source"] == primary_code if merged else slice(None)
    row.update(_inner_chambers(c["station"][own], c["chamber"][own]))
    row.update(_valleys(np.abs(c["station"][own]), _STATION_VALLEY_FIELDS))
    truth, all_idx, all_hits = _truth_match(c["llpidx"], settings["match_min_hits"])
    row.update(truth, hasTruth=has_truth)
    if has_time:
        # The times are the primary system's only (CSC Tpeak/Twire): the RPC
        # hits a merged cluster picked up are on a different clock and are
        # dated apart, by the rpcBx* fields.
        mine = c["source"] == primary_code if merged else slice(None)
        row.update(_hit_time(c["time"][mine], c["twire"][mine],
                             settings["oot_time_cut"], has_wire))
    if merged:
        row.update(_rpc_content(c["source"], c["bx"], first))
    return row, all_idx, all_hits


def _cluster_hits(hits, eps, min_samples, settings, merged=False, labels=None):
    """Cluster one (possibly merged) flat hit collection -> cluster records.

    ``hits`` is a :func:`_flat_hits` dict, or several of them run through
    :func:`_merge_hits`; ``merged`` adds the fields that only mean something
    when more than one system went in (the RPC timing estimate, the RPC hit
    content and which system the innermost hit came from).  A system with a
    rechit time gets the time fields of :func:`_hit_time` (CSC: Tpeak and
    Twire).  The labelling is :func:`cluster_labels` with
    ``settings["cluster_algorithm"]``.

    *labels*, if given, are the per-hit labels of an earlier clustering of the
    same hits (flat, aligned with *hits*, -1 = in no cluster): the labelling
    is skipped and only the fields are computed.  That is how the
    ``cluster_fields`` step rebuilds the fields of the clusters a cluster
    ntuple stores (``<rechits>.clusterIdx``).

    Events are processed as slices of the flat arrays; what is computed per
    cluster is in :func:`_one_cluster`.  Returns ``(clusters, labels)``: the
    cluster records and the flat per-hit labels.
    """
    counts = hits["counts"]
    offsets = np.concatenate([[0], np.cumsum(counts)])
    has_time, has_truth = hits["has_time"], hits["has_truth"]
    has_wire = hits["has_wire"]
    algorithm = settings["cluster_algorithm"]

    fields = _cluster_fields(has_time, merged)
    out = {f: [] for f in fields}
    # Per cluster, every LLP clearing match_min_hits and its hit count.
    all_idx, all_hits = [], []
    nclu = np.zeros(len(counts), dtype=np.int64)
    given = labels is not None
    hit_labels = (np.asarray(labels, dtype=np.int64) if given
                  else np.full(int(counts.sum()), -1, dtype=np.int64))

    for i in range(len(counts)):
        s = slice(offsets[i], offsets[i + 1])
        if given:
            ev_labels = hit_labels[s]
            if not len(ev_labels) or ev_labels.max() < 0:
                continue
            present = np.unique(ev_labels[ev_labels >= 0])
            if not np.array_equal(present, np.arange(len(present))):
                raise ValueError(f"cluster labels of event {i} are not 0..n-1: "
                                 f"{present.tolist()}")
        elif counts[i] < min_samples:
            continue
        event = {name: hits[name][s] for name in _HIT_ARRAYS}
        if not given:
            ev_labels = cluster_labels(event, eps, min_samples, algorithm)
            hit_labels[s] = ev_labels
        nclu[i] = ev_labels.max() + 1
        for k in range(nclu[i]):
            in_cluster = ev_labels == k
            cluster = {name: values[in_cluster] for name, values in event.items()}
            row, idx, n_hits = _one_cluster(cluster, has_truth, has_time,
                                            has_wire, merged, hits["code"],
                                            settings)
            for f in fields:
                out[f].append(row[f])
            all_idx.append(idx)
            all_hits.append(n_hits)

    clusters = ak.zip({
        f: ak.unflatten(np.asarray(v, dtype=_FIELD_DTYPES.get(f, np.float64)), nclu)
        for f, v in out.items()})
    # (event, cluster, matched-LLP): variable length, so attached after the
    # zip of the per-cluster scalars rather than inside it.
    for name, vals in (("matchedLLPIdxAll", all_idx),
                       ("matchedLLPHitsAll", all_hits)):
        inner = ak.unflatten(
            np.concatenate(vals) if vals else np.zeros(0, dtype=np.int64),
            np.array([len(v) for v in vals], dtype=np.int64))
        clusters = ak.with_field(clusters, ak.unflatten(inner, nclu), name)
    return clusters, hit_labels


def _cluster_system(rechits, timefield, eps, min_samples, settings, system="csc",
                    labels=None, return_labels=False):
    """Cluster one rechit system -> jagged record array of clusters.

    *labels*: see :func:`_cluster_hits`.  With *return_labels* the flat
    per-hit labels come back too, as ``(clusters, labels)``.
    """
    clusters, hit_labels = _cluster_hits(_flat_hits(rechits, timefield, system),
                                         eps, min_samples, settings,
                                         labels=labels)
    return (clusters, hit_labels) if return_labels else clusters


def _cluster_merged(components, eps, min_samples, settings, labels=None,
                    return_labels=False):
    """Cluster several rechit collections together.

    ``components`` is a list of ``(rechits, timefield, system)``; the first
    entry is the primary system, which names the resulting collection and
    supplies the ``time`` field.  Used by the RPC-merged configuration, where
    the RPC rechits of one region are clustered with the barrel (DT) or endcap
    (CSC) system they overlap instead of on their own, so a shower seen by both
    becomes one cluster with an RPC time attached.

    *labels* (one flat array per component) and *return_labels* as for
    :func:`_cluster_system`; the labels come back one array per component.
    """
    hits = _merge_hits([_flat_hits(rechits, timefield, system)
                        for rechits, timefield, system in components])
    dests = hits.get("component_dest", [np.arange(int(hits["counts"].sum()))])
    merged_labels = None
    if labels is not None:
        merged_labels = np.full(int(hits["counts"].sum()), -1, dtype=np.int64)
        for dest, lab in zip(dests, labels):
            merged_labels[dest] = lab
    clusters, hit_labels = _cluster_hits(hits, eps, min_samples, settings,
                                         merged=True, labels=merged_labels)
    if not return_labels:
        return clusters
    return clusters, [hit_labels[dest] for dest in dests]
