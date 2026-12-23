"""Assorted helpers for the derived columns: object selection, isolation, jet ID.

Which reconstructed objects count as prompt activity is config, not code, and it
is config in the ordinary place: :func:`_selected_objects` evaluates one
**selections.yaml** entry, so a prompt-object cut is written exactly like every
other object cut in the package.  :func:`_cluster_isolation` measures the dR
from every cluster centroid to the closest survivor of
:data:`ISO_SELECTIONS`.

:func:`_jet_id` is the official jsonpog jet-ID decision, which 2024 NanoAOD no
longer stores as ``Jet_jetId``.  The ``jet_id`` step attaches it to
``events.Jet`` as a plain column, so a selection asks for
``events.Jet.tightLepVetoId`` rather than calling a function that only exists
inside one expression scope.
"""

from __future__ import annotations

import functools

import awkward as ak
import numpy as np

from suep_plot.fill import compile_expr



# drMuon / drJet in events with no reconstructed muon / jet at all.  Such a
# cluster is maximally isolated, so the sentinel is larger than any physical dR
# (which cannot exceed ~2*pi) and passes every isolation cut without the cut
# expression needing an isnan leg.  It lands in the overflow of the dR
# histograms, which fold it into their last bin ('flow: sum', the default), so
# the count of clusters with no prompt object stays visible on the plot.
NO_OBJECT_DR = 999.0


def _dr_to_nearest(clusters, objects):
    """dR from each cluster centroid to the closest object in the event.

    :data:`NO_OBJECT_DR` in events with no such object.  Written out by hand
    because the cluster collection is a plain record array without vector
    behaviour, so ``.nearest()`` is unavailable.
    """
    deta = clusters.eta[:, :, None] - objects.eta[:, None, :]
    dphi = (clusters.phi[:, :, None] - objects.phi[:, None, :] + np.pi) % (2 * np.pi) - np.pi
    return ak.fill_none(ak.min(np.sqrt(deta ** 2 + dphi ** 2), axis=2), NO_OBJECT_DR)


# The selections.yaml entries the cluster isolation is measured against, and
# the dR field each one produces.  Both are object-level selections over a
# prompt collection; see docs/derived-columns.md.
ISO_SELECTIONS = {"drMuon": "muon_sel_foriso", "drJet": "jet_sel_foriso"}


def _selected_objects(events, name, selection):
    """Objects passing a selections.yaml entry, or None if its collection is absent.

    *selection* is the entry's ``Selection`` -- a ``collection`` naming what the
    per-object mask is over, and an ``expression`` in the ordinary config
    dialect (``events.Muon.pt > 10``, the same one histograms.yaml uses).  A
    missing collection is not an error: a file with no ``Muon`` branch simply
    has no muon to be near, which :func:`_cluster_isolation` turns into the
    "maximally isolated" sentinel.
    """
    keep = _selection_mask(events, name, selection)
    return None if keep is None else events[selection.collection][keep]


def _selection_mask(events, name, selection):
    """The per-object mask of a selections.yaml entry (see
    :func:`_selected_objects`), or None if its collection is absent."""
    collection = selection.collection
    if not collection:
        raise ValueError(
            f"selections.yaml: '{name}' is used to select objects, so it needs a "
            "'collection:' naming the collection its expression masks (e.g. Muon)")
    if collection not in events.fields:
        return None

    try:
        return compile_expr(selection.expression)(events)
    except Exception as exc:
        raise ValueError(
            f"selections.yaml: '{name}' failed on collection '{collection}': "
            f"{selection.expression!r}\n  {type(exc).__name__}: {exc}") from exc


# The optional selections.yaml entries that pick the rechits the clustering is
# run on, by the rechit collection each one masks.  An entry left out of a set
# means "every rechit of that system", so a set without any of them clusters
# exactly as before.  See docs/derived-columns.md.
CLUSTER_HIT_SELECTIONS = {"cscRechits": "csc_rechit_forclustering",
                          "dtRecHits": "dt_rechit_forclustering",
                          "rpcRecHits": "rpc_rechit_forclustering"}


def cluster_hit_selection_errors(selections) -> list[str]:
    """Problems with the rechit preselection entries of a selections.yaml.

    Each one must mask the collection its name promises, or the mask would be
    applied to a collection of a different length.
    """
    errors = []
    for coll, name in CLUSTER_HIT_SELECTIONS.items():
        sel = (selections or {}).get(name)
        if sel is not None and sel.collection != coll:
            errors.append(
                f"selections.yaml: '{name}' selects the rechits the clustering "
                f"runs on, so it needs 'collection: {coll}' "
                f"(got {sel.collection!r})")
    return errors


def _clustering_rechits(events, selections):
    """The rechit collections the clustering runs on, by collection name.

    Each is the full collection, or only the rechits passing its
    :data:`CLUSTER_HIT_SELECTIONS` entry when the set defines one.  The second
    return value says whether any entry was defined, i.e. whether the
    ``*Sel`` LLP fields mean something different from the plain ones.  The
    third holds each collection's per-rechit mask (None: every rechit), which
    maps a per-hit result of the clustering back onto the full collection.
    """
    errors = cluster_hit_selection_errors(selections)
    if errors:
        raise ValueError("\n".join(errors))
    hits, masks, any_selected = {}, {}, False
    for coll, name in CLUSTER_HIT_SELECTIONS.items():
        sel = (selections or {}).get(name)
        if sel is None:
            hits[coll], masks[coll] = events[coll], None
            continue
        any_selected = True
        masks[coll] = _selection_mask(events, name, sel)
        hits[coll] = None if masks[coll] is None else events[coll][masks[coll]]
    return hits, any_selected, masks


def _cluster_isolation(clusters, objects):
    """Attach one dR field per :data:`ISO_SELECTIONS` entry to *clusters*.

    *objects* maps the dR field name to the selected collection (or None when
    that collection is absent from the file, in which case the field is
    skipped -- a config referencing it then fails at expression validation
    rather than filling zeros).
    """
    for field, objs in objects.items():
        if objs is not None:
            clusters = ak.with_field(clusters, _dr_to_nearest(clusters, objs), field)
    return clusters


def _leading(objects):
    """The highest-pT object of each event, None where there is none.

    By pT rather than by position: the JEC can change the stored order.
    """
    return ak.firsts(objects[ak.argmax(objects.pt, axis=1, keepdims=True)])


def _jet_met_angles(clusters, jets, met):
    """Attach the angles between *clusters* and the leading jet and the MET.

    ``dphiLeadJet``, ``detaLeadJet`` and ``drLeadJet`` are to the highest-pT
    one of *jets*, ``dphiMET`` is to *met*.  All are absolute values.  Without
    a jet in the event the first three are NaN, which no histogram fills and
    no cut passes.  *jets* or *met* is None if its collection is absent from
    the file; its fields are then left out, as in :func:`_cluster_isolation`.
    """
    def abs_dphi(phi):
        return abs((clusters.phi - phi + np.pi) % (2 * np.pi) - np.pi)

    if jets is not None:
        lead = _leading(jets)
        dphi = abs_dphi(ak.fill_none(lead.phi, np.nan))
        deta = abs(clusters.eta - ak.fill_none(lead.eta, np.nan))
        clusters = ak.with_field(clusters, dphi, "dphiLeadJet")
        clusters = ak.with_field(clusters, deta, "detaLeadJet")
        clusters = ak.with_field(clusters, np.sqrt(deta ** 2 + dphi ** 2), "drLeadJet")
    if met is not None:
        clusters = ak.with_field(clusters, abs_dphi(met.phi), "dphiMET")
    return clusters


@functools.lru_cache(maxsize=None)
def _jet_id_evaluator(era, algo, level):
    """The official jsonpog jet-ID evaluator (cached; opening the gz is slow)."""
    import correctionlib

    from suep_plot.jme import payload_path

    key = {"tight": f"{algo}_Tight",
           "tightlepveto": f"{algo}_TightLeptonVeto"}[level]
    # Same resolution as the JEC, so the ID and the calibration come from one
    # campaign directory rather than drifting apart.
    return correctionlib.CorrectionSet.from_file(
        payload_path(era, "jetid.json.gz"))[key]


def _jet_id(jets, level, era, algo="AK4PUPPI"):
    """Per-jet ID decision as a jagged boolean.

    2024 NanoAOD dropped ``Jet_jetId``; the JME prescription is to recompute it
    from the PF energy fractions and multiplicities, which the official
    ``jetid.json.gz`` does -- so the thresholds live in the central payload
    rather than being copied into this file.
    """
    counts = ak.num(jets)
    flat = {name: ak.to_numpy(ak.flatten(jets[field]))
            for name, field in (("eta", "eta"), ("chHEF", "chHEF"),
                                ("neHEF", "neHEF"), ("chEmEF", "chEmEF"),
                                ("neEmEF", "neEmEF"), ("muEF", "muEF"),
                                ("chMultiplicity", "chMultiplicity"),
                                ("neMultiplicity", "neMultiplicity"),
                                ("multiplicity", "nConstituents"))}
    for key in ("chMultiplicity", "neMultiplicity", "multiplicity"):
        flat[key] = flat[key].astype(np.int32)

    evaluator = _jet_id_evaluator(era, algo, level)
    passed = evaluator.evaluate(*[flat[i.name] for i in evaluator.inputs])
    return ak.unflatten(passed.astype(bool), counts)
