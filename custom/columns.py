"""The MDS derived columns: ``derive(events, settings) -> events``.

The processor calls this once per chunk, before filling histograms, and uses
the returned array in place of ``events``.  On MDSNANO samples (detected by the
presence of ``cscRechits``) it attaches:

``events.llp``
    One entry per generated LLP -- kinematics, decay vertex, decay-volume
    flags, per-system truth rechit counts, reconstruction flags and the
    eta-phi spread of its matched rechits.  Empty on samples without truth,
    so llp-based expressions still evaluate.
``events.cscCluster`` / ``events.dtCluster`` / ``events.rpcCluster``
    Clusters (DBSCAN or CA) of the muon-system rechits -- size, position, timing,
    shape moments, isolation from prompt objects, and the truth match.  Which
    collections exist depends on ``rpc_mode`` (no ``rpcCluster`` outside
    ``separate``).

Which of the steps below run, and with what parameters, comes from the config
set's ``columns.yaml`` -- see **docs/derived-columns.md** for the field-by-field
reference, the parameter list and what each step costs.  Nothing here reads the
environment or module state: :func:`configure` returns a
:class:`params.Settings` and the pipeline is handed it, so a run is reproducible
from its config directory alone and a worker process cannot lose it.

Module layout: this file holds only the pipeline (:func:`derive` and the
``_step_*`` functions) and re-exports the helpers, so ``import custom.columns``
still gives the whole interface.  ``params.py`` owns the schema, ``clustering.py``
the clustering, ``llp.py`` the gen-level collection, ``helpers.py`` object selection, isolation dR and the jet ID.
"""

from __future__ import annotations

import awkward as ak
import numpy as np

# The settings and the helpers the pipeline below calls.
from .clustering import _cluster_merged, _cluster_system, _match_rpc
from .helpers import (CLUSTER_HIT_SELECTIONS, ISO_SELECTIONS, NO_OBJECT_DR,
                      _cluster_isolation, _clustering_rechits, _dr_to_nearest,
                      _jet_id, _jet_met_angles, _selected_objects,
                      cluster_hit_selection_errors)
from .llp import _build_llps, _empty_llps, _key_matches, _llp_rechit_dr
from .params import (DEFAULT_PARAMS, DEFAULTS, LLP_PDGID, PARAM_SPEC,
                     STEP_DEPS, Settings, _cluster_params, configure)

# Re-exported so this module stays the single entry point for the package:
# notebooks, scripts/event_display.py and tests reach the helpers through
# ``custom.columns``, whichever file they now live in.
from .clustering import (  # noqa: F401
    SOURCE_CODES, _flat_chamber_code, _flat_layer_key, _flat_zlayer_key)
from .helpers import _jet_id_evaluator  # noqa: F401
from .llp import _dr_field_names, _dr_kernel, _llpidx_is_genpart_index  # noqa: F401


__all__ = ["derive", "configure", "validate", "Settings", "DEFAULTS", "DEFAULT_PARAMS",
           "PARAM_SPEC", "STEP_DEPS", "NO_OBJECT_DR", "LLP_PDGID",
           "CLUSTER_HIT_SELECTIONS"]


# The cluster collections, in the order they are built and attached; with
# rpc_mode merge/match there is no "rpc" entry (its rechits belong to the
# other two).
_CLUSTER_SYSTEMS = (("csc", "CSC"), ("dt", "DT"), ("rpc", "RPC"))


def _hit_fields(SYS, settings):
    """The ``llp.nHits*`` fields one cluster system's rechits are counted in.

    Only ``rpc_mode: merge`` puts RPC rechits *inside* a cluster, so only there
    do they belong in the denominator of ``clusterHitFrac``; under ``match``
    they sit next to the cluster and are counted by ``nRPCHits``.
    """
    if settings["rpc_mode"] != "merge":
        return (SYS,)
    return {"CSC": ("CSC", "RPCEndcap"), "DT": ("DT", "RPCBarrel")}[SYS]


class _Context:
    """Work area the steps hand to each other (see :func:`derive`).

    ``events`` and ``llp`` are rebuilt by ``ak.with_field``, so the steps
    reassign them on the context rather than mutating arrays in place.

    ``settings`` is the resolved :class:`params.Settings` for *this* call.  The
    steps read it off the context and pass it down to the helpers; no module
    state is involved, so a process that was handed a config cannot lose it on
    the way to the code that acts on it, and two configurations can run side by
    side (an eps scan in a notebook) without one clobbering the other.
    """

    def __init__(self, events, settings, selections=None):
        self.settings = settings
        self.steps = settings.steps
        # The config set's selections.yaml.  Steps that need to *select* objects
        # read their cut from here rather than carrying a second copy of the
        # expression language in columns.yaml (see _step_cluster_isolation).
        self.selections = selections or {}
        self.events = events
        self.has_truth = "SUEPGenPart" in events.fields
        # The rechits the clustering runs on, by collection: the full
        # collections, or only those passing the set's rechit preselection
        # (helpers.CLUSTER_HIT_SELECTIONS).  ``has_hit_selection`` is True when
        # the set defines any, which is when the LLP steps add their ``*Sel``
        # fields.  Built on first use (see ``cluster_rechits``), so a set that
        # runs no rechit step never evaluates the cuts.
        self._cluster_rechits = None
        self._cluster_hit_masks = None
        self.has_hit_selection = any(
            name in self.selections for name in CLUSTER_HIT_SELECTIONS.values())
        self.clusters = {}
        self.llp = None
        # Per-event LLP identifiers the rechit ``llpIdx`` branches are compared
        # against; set by the ``llp`` step (see _step_llp).
        self.match_key = None

    @property
    def cluster_rechits(self):
        """``{collection: rechits}`` the clustering runs on (see __init__)."""
        if self._cluster_rechits is None:
            self._cluster_rechits, _, self._cluster_hit_masks = _clustering_rechits(
                self.events, self.selections)
        return self._cluster_rechits

    @property
    def cluster_hit_masks(self):
        """``{collection: mask or None}`` that picked :attr:`cluster_rechits`."""
        if self._cluster_hit_masks is None:
            self.cluster_rechits
        return self._cluster_hit_masks


def validate(settings, selections) -> list[str]:
    """Problems with a config set that :func:`derive` would only hit mid-run.

    Called by the framework before any input file is opened (``suep-run``,
    ``suep-config check``, the shipped-configs test), so a set that cannot work
    fails in a second with a message instead of on the first chunk.
    """
    errors = []
    if "cluster_isolation" in settings.steps:
        missing = [n for n in ISO_SELECTIONS.values() if n not in (selections or {})]
        if missing:
            errors.append(
                f"selections.yaml: the 'cluster_isolation' step needs {missing}, "
                "which this config set does not define.  Define them (object-level "
                "selections with a 'collection:'), or drop the step from "
                "columns.yaml if the set needs no cluster isolation.")
    errors += cluster_hit_selection_errors(selections)
    return errors


def derive(events, settings=None, selections=None):
    """Attach the MDS LLP/cluster collections (MDSNANO samples only).

    Runs the optional helpers selected by :func:`configure` (all of them by
    default) and attaches whatever they produced.  Fields belonging to a
    disabled step are deliberately absent, so a config referencing them fails
    at expression validation rather than silently filling zeros.

    *settings* is a :class:`params.Settings` from :func:`configure`; omitting
    it runs on the defaults.  *selections* is the config set's loaded
    ``selections.yaml``, which the steps that select objects read their cuts
    from.  Nothing is read from module state, so the caller -- the processor, a
    notebook, a test -- always knows what it configured.
    """
    if "cscRechits" not in events.fields:
        return events

    ctx = _Context(events, DEFAULTS if settings is None else settings, selections)
    if ctx.settings["cached_clusters"]:
        _load_cached_clusters(ctx)
    for step in ctx.steps:
        _STEP_FUNCS[step](ctx)

    events = ctx.events
    if ctx.llp is not None:
        events = ak.with_field(events, ctx.llp, "llp")
    for sys, _ in _CLUSTER_SYSTEMS:
        if sys in ctx.clusters:
            events = ak.with_field(events, ctx.clusters[sys], sys + "Cluster")
    return events


def _load_cached_clusters(ctx):
    """Take the clusters from the events (a cluster ntuple, ``suep-skim``).

    They stand in for the ``clusters`` step: ``cluster_isolation`` then runs
    on them as on fresh ones, and :func:`derive` attaches them back.
    """
    from suep_plot.skim import restore_nested

    ctx.events = restore_nested(ctx.events)
    for sys, _ in _CLUSTER_SYSTEMS:
        if sys + "Cluster" in ctx.events.fields:
            ctx.clusters[sys] = ctx.events[sys + "Cluster"]
    if not ctx.clusters:
        raise ValueError("columns.yaml: cached_clusters is true but the events "
                         "carry no cscCluster / dtCluster: not a cluster ntuple")


def _step_clusters(ctx):
    """Cluster the rechit systems, DBSCAN or CA per ``cluster_algorithm`` (~35% of derive()).

    Three layouts, selected by the ``rpc_mode`` parameter: the three systems on
    their own ("separate"), the RPC rechits folded into the system they overlap
    ("merge", see :func:`_merged_clusters`), or the same CSC/DT clustering as
    "separate" with the RPC rechits associated to the finished clusters
    afterwards ("match", see :func:`_matched_clusters`).
    """
    mode = ctx.settings["rpc_mode"]
    if mode == "merge":
        _merged_clusters(ctx)
        return
    for sys, coll, timefield in _single_systems(mode):
        eps, min_samples = _cluster_params(sys, ctx.settings)
        ctx.clusters[sys], labels = _cluster_system(
            ctx.cluster_rechits[coll], timefield, eps, min_samples, ctx.settings,
            sys, return_labels=True)
        _attach_cluster_index(ctx, coll, labels)
    if mode == "match":
        _matched_clusters(ctx)


def _single_systems(mode):
    """``(system, collection, time field)`` clustered on their own under *mode*
    (not ``merge``): CSC and DT, and RPC too under ``separate``."""
    systems = (("csc", "cscRechits", "Tpeak"), ("dt", "dtRecHits", None))
    if mode == "separate":
        systems += (("rpc", "rpcRecHits", "Time"),)
    return systems


def _attach_cluster_index(ctx, coll, labels):
    """Store each rechit's cluster as ``events.<coll>.clusterIdx`` (int16).

    *labels* are the clustering's per-hit labels over the rechits it ran on
    (:attr:`_Context.cluster_rechits`); a rechit the preselection dropped, or
    in no cluster, gets -1.  The index points into the cluster collection
    the rechit was clustered into: ``<sys>Cluster``, and under ``rpc_mode:
    merge`` ``dtCluster`` for a barrel RPC rechit and ``cscCluster`` for an
    endcap one.  A cluster ntuple stores it, so the ``cluster_fields`` step
    can rebuild the clusters' fields from their rechits.
    """
    rechits = ctx.events[coll]
    counts = ak.num(rechits, axis=1)
    mask = ctx.cluster_hit_masks.get(coll)
    if mask is None:
        index = labels
    else:
        index = np.full(int(ak.sum(counts)), -1, dtype=np.int64)
        index[np.asarray(ak.flatten(ak.fill_none(mask, False)), dtype=bool)] = labels
    rechits = ak.with_field(rechits, ak.unflatten(index.astype(np.int16), counts),
                            "clusterIdx")
    ctx.events = ak.with_field(ctx.events, rechits, coll)


def _step_cluster_fields(ctx):
    """Recompute the hit-based fields of cached clusters from their rechits.

    A cluster ntuple stores each rechit's cluster (``clusterIdx``, see
    :func:`_attach_cluster_index`), so every field the clustering derives
    from the hits -- position, shape, depth profile, time, truth match -- is
    rebuilt here with the current code, without clustering again.  A field
    added to clustering.py therefore reaches the ntuple sets without a
    re-skim.  The stored clusters keep what is not derived from their own
    hits (the RPC match of ``rpc_mode: match``; the isolation, which the
    ``cluster_isolation`` step remakes anyway).
    """
    events, settings = ctx.events, ctx.settings
    mode = settings["rpc_mode"]

    def labels(coll):
        hits = events[coll]
        if "clusterIdx" not in hits.fields:
            raise ValueError(
                f"cluster_fields: {coll} has no clusterIdx, so the ntuple predates "
                "v2 -- re-skim, or drop the step from columns.yaml")
        return np.asarray(ak.flatten(hits.clusterIdx), dtype=np.int64)

    if mode == "merge":
        rpc = events["rpcRecHits"]
        barrel, endcap = _rpc_regions(rpc)
        is_barrel = np.asarray(ak.flatten(rpc.Region)) == 0
        rpc_labels = labels("rpcRecHits")
        merged = (("csc", "cscRechits", "Tpeak", endcap, rpc_labels[~is_barrel]),
                  ("dt", "dtRecHits", None, barrel, rpc_labels[is_barrel]))
        for sys, coll, timefield, part, part_labels in merged:
            eps, min_samples = _cluster_params(sys, settings)
            fresh = _cluster_merged(
                [(events[coll], timefield, sys), (part, "Time", "rpc")], eps,
                min_samples, settings, labels=[labels(coll), part_labels])
            ctx.clusters[sys] = _refresh_fields(ctx.clusters[sys], fresh, sys)
        return
    for sys, coll, timefield in _single_systems(mode):
        if sys not in ctx.clusters:
            continue
        eps, min_samples = _cluster_params(sys, settings)
        fresh = _cluster_system(events[coll], timefield, eps, min_samples,
                                settings, sys, labels=labels(coll))
        ctx.clusters[sys] = _refresh_fields(ctx.clusters[sys], fresh, sys)


def _refresh_fields(cached, fresh, sys):
    """*cached* clusters with every field of *fresh* written over them."""
    if ak.any(ak.num(cached, axis=1) != ak.num(fresh, axis=1)):
        raise ValueError(f"cluster_fields: the rechits' clusterIdx makes other "
                         f"{sys} clusters than the ntuple's {sys}Cluster")
    for field in fresh.fields:
        cached = ak.with_field(cached, fresh[field], field)
    return cached


def _rpc_regions(rpc):
    """The RPC rechits *rpc* split into (barrel, endcap) by their ``Region`` branch.

    ``Region`` is 0 in the barrel and +-1 in the two endcaps, so the barrel
    wheels pair with DT and the endcap disks with CSC -- the two are at the
    same radii / z as the system they are read out alongside.
    """
    return rpc[rpc.Region == 0], rpc[rpc.Region != 0]


def _merged_clusters(ctx):
    """Clustering with the RPC rechits merged into the overlapping system.

    Barrel RPC clusters with DT, endcap RPC with CSC, so a shower crossing
    both leaves one cluster instead of two that later have to be paired up.
    No ``rpcCluster`` collection is produced: every RPC rechit has been offered
    to the clustering of the system it overlaps, and clustering it a second
    time on its own would double count it.  The RPC hits a cluster picked up
    are what date it (the ``rpcBx*`` fields) -- DT rechits carry
    no time branch at all, and the CSC ``Tpeak`` is on its own clock.
    """
    hits = ctx.cluster_rechits
    rpc = hits["rpcRecHits"]
    barrel, endcap = _rpc_regions(rpc)
    eps, min_samples = _cluster_params("csc", ctx.settings)
    ctx.clusters["csc"], (csc_labels, endcap_labels) = _cluster_merged(
        [(hits["cscRechits"], "Tpeak", "csc"), (endcap, "Time", "rpc")],
        eps, min_samples, ctx.settings, return_labels=True)
    eps, min_samples = _cluster_params("dt", ctx.settings)
    ctx.clusters["dt"], (dt_labels, barrel_labels) = _cluster_merged(
        [(hits["dtRecHits"], None, "dt"), (barrel, "Time", "rpc")],
        eps, min_samples, ctx.settings, return_labels=True)
    _attach_cluster_index(ctx, "cscRechits", csc_labels)
    _attach_cluster_index(ctx, "dtRecHits", dt_labels)
    # Each RPC rechit went to one of the two: barrel to DT, endcap to CSC.
    is_barrel = np.asarray(ak.flatten(rpc.Region)) == 0
    rpc_labels = np.full(len(is_barrel), -1, dtype=np.int64)
    rpc_labels[is_barrel] = barrel_labels
    rpc_labels[~is_barrel] = endcap_labels
    _attach_cluster_index(ctx, "rpcRecHits", rpc_labels)


def _matched_clusters(ctx):
    """Date the finished CSC/DT clusters with the RPC rechits around them.

    The counterpart of :func:`_merged_clusters`: same RPC fields on the same
    two collections, but the clustering never saw an RPC rechit, so the
    cluster variables are bit-identical to a ``rpc_mode: separate`` run and
    only the RPC annotation is new.  See :func:`clustering._match_rpc`.
    """
    barrel, endcap = _rpc_regions(ctx.cluster_rechits["rpcRecHits"])
    for sys, rpc in (("csc", endcap), ("dt", barrel)):
        eps, _ = _cluster_params(sys, ctx.settings)
        ctx.clusters[sys] = _match_rpc(ctx.clusters[sys], rpc, eps, sys)


def _step_jerc(ctx):
    """JEC on events.Jet, in place; plus JER smearing on MC.

    JEC/JER rescale pT and mass and leave eta/phi alone, so this reaches the
    cluster dR only through the ``iso_jet_pt`` threshold -- but the threshold is
    exactly what the jet selection is for, so the correction has to come first.

    Data is corrected too, with the era's ``*_DATA`` tag: ``L1L2L3Res`` carries
    the residual corrections that exist precisely for data.  Only the JER
    smearing is MC-only.  ``genWeight`` is the MC marker (``has_truth`` is False
    for the non-SUEP MC too, so it cannot be used here).
    """
    if not ctx.settings["jerc"] or "Jet" not in ctx.events.fields:
        return

    from suep_plot.jme import DEFAULTS, correct_jets

    era, algo = ctx.settings["jerc_era"], ctx.settings["jerc_algo"]
    if "genWeight" in ctx.events.fields:
        ctx.events = correct_jets(ctx.events, era=era, algo=algo)
        return

    tag = ctx.settings["jerc_data_tag"] or DEFAULTS.get(era, {}).get("jec_tag_data")
    if tag is None:
        raise ValueError(
            f"columns.yaml: jerc is on and this is data, but era '{era}' has no "
            "jec_tag_data in suep_plot.jme.DEFAULTS -- set jerc_data_tag "
            "explicitly, or jerc: false to leave data jets uncorrected.")
    ctx.events = correct_jets(ctx.events, era=era, algo=algo,
                              jec_tag=tag, smear=False)


def _step_jet_id(ctx):
    """``events.Jet.tightId`` / ``.tightLepVetoId`` from the official payload.

    2024 NanoAOD dropped ``Jet_jetId``, so the ID has to be recomputed from the
    PF energy fractions and multiplicities.  Attaching it as a *column* rather
    than exposing a ``jet_id()`` function to one privileged expression scope is
    what lets a jet cut be written in ``selections.yaml`` -- and read in
    ``histograms.yaml`` -- like any other field.

    JEC leaves the energy fractions, the multiplicities and eta alone, so the
    decision does not depend on whether ``jerc`` ran first.
    """
    if "Jet" not in ctx.events.fields:
        return
    jets, era = ctx.events.Jet, ctx.settings["jerc_era"]
    for level, field in (("tight", "tightId"), ("tightlepveto", "tightLepVetoId")):
        jets = ak.with_field(jets, _jet_id(jets, level, era), field)
    ctx.events = ak.with_field(ctx.events, jets, "Jet")


def _step_cluster_isolation(ctx):
    """dR from each cluster centroid to the nearest selected prompt object.

    Also the angles to the leading selected jet and to the PUPPI MET
    (:func:`helpers._jet_met_angles`), which need the same objects.

    Which muons and jets count as prompt activity is an ordinary object
    selection, so it lives in the config set's ``selections.yaml`` under the
    names in :data:`helpers.ISO_SELECTIONS` -- written the same way as every
    other cut, and usable as one.
    """
    missing = [n for n in ISO_SELECTIONS.values() if n not in ctx.selections]
    if missing:
        raise ValueError(
            f"selections.yaml: the 'cluster_isolation' step needs {missing}, "
            "which this config set does not define.  Each is an object-level "
            "selection with a 'collection:' naming what it masks; see "
            "docs/derived-columns.md.")

    selected = {name: _selected_objects(ctx.events, name, ctx.selections[name])
                for name in ISO_SELECTIONS.values()}

    # How many prompt objects each event has, as an event-level column named
    # after the selection ("n_jet_sel_foriso").  A histogram can then count
    # them without restating the cut -- the count and the isolation are the
    # same selection by construction, so retuning it moves both.
    for name, objs in selected.items():
        if objs is not None:
            ctx.events = ak.with_field(ctx.events, ak.num(objs), "n_" + name)

    objects = {field: selected[name] for field, name in ISO_SELECTIONS.items()}
    met = ctx.events.PuppiMET if "PuppiMET" in ctx.events.fields else None
    for sys, clusters in ctx.clusters.items():
        clusters = _cluster_isolation(clusters, objects)
        ctx.clusters[sys] = _jet_met_angles(clusters, objects["drJet"], met)


def _step_llp(ctx):
    """The ``events.llp`` collection (empty on samples without truth)."""
    if not ctx.has_truth:
        ctx.llp = _empty_llps(ctx.events, ctx.settings,
                              with_sel=ctx.has_hit_selection)
        return
    ctx.llp = _build_llps(ctx.events)
    # The rechit truth branch ``llpIdx`` uses one of two conventions depending
    # on the producer: the SUEPGenPart index of the LLP (post-Geant4-fix,
    # SUEPs_Gen2; the default) or the ordinal LLP index within the event
    # (pre-fix, SUEPs_Gen; llpidx_convention: ordinal).  Match against the LLP
    # field in the same space.
    ctx.match_key = (ctx.llp.gidx
                     if ctx.settings["llpidx_convention"] == "genpart"
                     else ctx.llp.lidx)


def _llp_hit_counts(rechits, match_key):
    """Per-LLP truth rechit counts in each system of *rechits* (by collection)."""
    barrel, endcap = _rpc_regions(rechits["rpcRecHits"])
    nhits = {}
    for sys, hits in (("CSC", rechits["cscRechits"]),
                      ("DT", rechits["dtRecHits"]),
                      ("RPC", rechits["rpcRecHits"]),
                      # The two RPC regions on their own: the denominators
                      # of the merged clustering (see _step_llp_reco).
                      ("RPCBarrel", barrel), ("RPCEndcap", endcap)):
        nhits[sys] = _key_matches(match_key, hits.llpIdx)[0]
    nhits["Total"] = nhits["CSC"] + nhits["DT"] + nhits["RPC"]
    return nhits


def _step_llp_hits(ctx):
    """Per-LLP truth rechit counts, per system and pooled.

    ``nHits<SYS>`` counts every rechit.  When the set preselects the rechits
    the clustering runs on (helpers.CLUSTER_HIT_SELECTIONS), the same counts
    over the selected rechits only are added as ``nHits<SYS>Sel``.
    """
    if not ctx.has_truth:
        return               # _empty_llps already carries the fields
    variants = [("", {c: ctx.events[c] for c in CLUSTER_HIT_SELECTIONS})]
    if ctx.has_hit_selection:
        variants.append(("Sel", ctx.cluster_rechits))
    llp = ctx.llp
    for suffix, rechits in variants:
        for sys, n in _llp_hit_counts(rechits, ctx.match_key).items():
            llp = ak.with_field(llp, n, "nHits" + sys + suffix)
    ctx.llp = llp


def _step_llp_reco(ctx):
    """Reconstruction flags: LLP has a truth-matched DBSCAN cluster."""
    if not ctx.has_truth:
        return               # _empty_llps already carries the fields
    llp, reco = ctx.llp, {}
    for sys, SYS in _CLUSTER_SYSTEMS:
        if sys not in ctx.clusters:
            continue
        clusters = ctx.clusters[sys]
        # (ev, nLLP, nCluster, nMatchedLLP) -> does this LLP clear
        # match_min_hits in this cluster?  Every LLP in the cluster counts,
        # not just the dominant one: two showers landing in one cluster are
        # both reconstructed, and crediting only the larger one understates
        # the efficiency for the samples whose LLPs shower most readily.
        pair = (ctx.match_key[:, :, None, None]
                == clusters.matchedLLPIdxAll[:, None, :, :])
        sel = ak.any(pair, axis=3)
        # ... and how many of the cluster's hits are this LLP's own.
        own = ak.sum(ak.where(pair, clusters.matchedLLPHitsAll[:, None, :, :], 0),
                     axis=3)
        reco[sys] = ak.any(sel, axis=2)
        # (2) number of DBSCAN clusters truth-matched to each LLP
        nclu = ak.values_astype(ak.sum(sel, axis=2), np.int64)
        llp = ak.with_field(llp, nclu, "nRecoCluster" + SYS)
        # (2b) which cluster: the one holding most of this LLP's hits, as an
        # index into events.<sys>Cluster; -1 when the LLP has none.  Keeping
        # it means the cluster is still reachable from the LLP even when it
        # is shared, so nothing about the association is lost.
        cidx = ak.values_astype(ak.argmax(own, axis=2, mask_identity=False),
                                np.int64)
        llp = ak.with_field(llp, ak.where(reco[sys], cidx, -1),
                            "matchedClusterIdx" + SYS)
        # (3) fraction of the LLP's matched rechits captured by its best
        # matched cluster -- its *own* hits there, so a shared cluster is not
        # credited with its rival's, divided by the LLP's total matched
        # rechits in the system.  NaN when the LLP has no matched rechit.
        best = ak.fill_none(ak.max(own, axis=2), 0)
        # With rpc_mode: merge the cluster also holds the RPC rechits of the
        # region it covers, so those count towards the LLP's hits in "this
        # system" (see _hit_fields; under "match" they do not).
        # The plain fraction is over every rechit, so it also measures what
        # a rechit preselection lost; the "Sel" one is over the preselected
        # rechits only, i.e. the clustering's own efficiency.
        suffixes = ("", "Sel") if ctx.has_hit_selection else ("",)
        for suffix in suffixes:
            nh = sum(llp["nHits" + name + suffix]
                     for name in _hit_fields(SYS, ctx.settings))
            frac = ak.where(nh > 0, best / ak.where(nh > 0, nh, 1), np.nan)
            llp = ak.with_field(llp, frac, "clusterHitFrac" + SYS + suffix)
    for sys, SYS in _CLUSTER_SYSTEMS:
        if sys in reco:
            llp = ak.with_field(llp, reco[sys], "reco" + SYS)
    any_reco = None
    for flag in reco.values():
        any_reco = flag if any_reco is None else (any_reco | flag)
    ctx.llp = ak.with_field(llp, any_reco, "reco")


def _step_llp_shape(ctx):
    """Eta-phi spread of each LLP's truth-matched rechits.

    Per system and for the three pooled ("Total", matching nHitsTotal).  The
    per-system passes also write each matched rechit's dR to its LLP's centroid
    back onto the rechit collection (``drLLP``, plus the ``matchedLLP`` flag).
    Samples without truth branches get the same fields (all NaN / False), so
    the configs evaluate on background as well.
    """
    events, llp = ctx.events, ctx.llp
    nllp = ak.num(llp.pt)
    for sys, coll in (("CSC", "cscRechits"), ("DT", "dtRecHits"),
                      ("RPC", "rpcRecHits")):
        rechits = events[coll]
        counts = ak.num(rechits.Eta)
        hit_dr = np.full(int(ak.sum(counts)), np.nan)
        if ctx.has_truth:
            for f, v in _llp_rechit_dr(events, [coll], ctx.match_key,
                                       ctx.settings, hit_dr=hit_dr).items():
                llp = ak.with_field(llp, ak.unflatten(v, nllp), f + sys)
        matched = (rechits.llpIdx >= 0 if "llpIdx" in rechits.fields
                   else ak.values_astype(ak.zeros_like(rechits.Eta), np.bool_))
        rechits = ak.with_field(rechits, ak.unflatten(hit_dr, counts), "drLLP")
        events = ak.with_field(events, ak.with_field(rechits, matched, "matchedLLP"),
                               coll)
    if ctx.has_truth:
        for f, v in _llp_rechit_dr(
                events, ["cscRechits", "dtRecHits", "rpcRecHits"],
                ctx.match_key, ctx.settings).items():
            llp = ak.with_field(llp, ak.unflatten(v, nllp), f + "Total")
    if ctx.has_truth and ctx.has_hit_selection:
        # The same spreads over the preselected rechits only ("Sel").  The
        # per-rechit drLLP written above stays the all-rechit one.
        sel = ctx.cluster_rechits
        for sys, colls in (("CSC", ["cscRechits"]), ("DT", ["dtRecHits"]),
                           ("RPC", ["rpcRecHits"]),
                           ("Total", ["cscRechits", "dtRecHits", "rpcRecHits"])):
            for f, v in _llp_rechit_dr(sel, colls, ctx.match_key,
                                       ctx.settings).items():
                llp = ak.with_field(llp, ak.unflatten(v, nllp), f + sys + "Sel")
    ctx.events, ctx.llp = events, llp


_STEP_FUNCS = {
    "jerc": _step_jerc,
    "jet_id": _step_jet_id,
    "clusters": _step_clusters,
    "cluster_fields": _step_cluster_fields,
    "cluster_isolation": _step_cluster_isolation,
    "llp": _step_llp,
    "llp_hits": _step_llp_hits,
    "llp_reco": _step_llp_reco,
    "llp_shape": _step_llp_shape,
}
assert set(_STEP_FUNCS) == set(STEP_DEPS)
