"""coffea processor: reads MDSNano via NanoEvents, fills histograms.

``SuepProcessor`` is a :class:`coffea.processor.ProcessorABC` whose ``process``
method fills the YAML-defined histograms for one chunk of NanoEvents.  It is
driven by :class:`coffea.processor.Runner` (one call per sample, keeping the
per-sample Slurm-array model), which handles file opening, schema application,
chunking and accumulation.  Event weights are managed with
:class:`coffea.analysis_tools.Weights`; corrections are registered via
:mod:`suep_plot.corrections`.  :func:`run_all` is ``suep-run``.
"""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import numpy as np

# Applies the scipy shim before coffea.lookup_tools is imported anywhere.
from . import _compat  # noqa: F401

from coffea import processor
from coffea.analysis_tools import Weights
from coffea.nanoevents import NanoAODSchema

from .checks import check_expressions, static_errors
from .config import fill_sources
from .configset import load_config_set
from .corrections import apply_corrections, build_correctors, correction_weights
from .fill import (build_histograms, fill_histograms, prefilter_mask, prepare_events,
                   selection_mask)
from .inputs import file_specs, lumi_mask_path, resolve_sample_files, select_samples
from .overlay import overlay_for_run
from .overlay_pool import pool_definition, require_plans
from .reweights import apply_reweights, reweight_weights
from .status import output_name


def _write_pickle_atomic(path: Path, payload) -> None:
    """Write *payload* so that *path* is either the old file or the whole new one.

    A task killed mid-write leaves only the temporary file (which ends in
    ``.tmp.<pid>``, so no ``*.pkl`` glob picks it up), never a truncated pickle
    under the real name.
    """
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            pickle.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


@dataclass
class ChunkCounts:
    """What a chunk had before anything was cut away from it."""

    n_read: int        # events read
    n_total: int       # after the lumi mask: what nevents and sumw count
    sumw: float        # genWeight sum of those (0 for data)


def select_and_overlay(events, *, is_data, lumi_mask, prefilter, sel_defs,
                       overlay, sample, filename, entry_start, entry_stop):
    """The front of the processing, before anything is derived.

    Lumi mask, prefilter, then the ZeroBias overlay -> ``(events, ChunkCounts)``.
    ``suep-run`` and ``suep-skim`` both go through here, so a cluster ntuple
    holds exactly the events a direct run would derive from.  *lumi_mask* is a
    ``keep(run, lumi)`` callable or None; *overlay* an ``overlay.Overlay`` or None.
    """
    # Certified lumi sections only, before anything is derived: the
    # clustering of a rejected event would be wasted work.
    n_read = len(events)
    if lumi_mask is not None:
        events = events[lumi_mask(events.run, events.luminosityBlock)]

    # Every event read (after the lumi mask) counts in sumw, nevents and
    # the cutflow's 'total', whether or not the prefilter keeps it.
    n_total = len(events)
    # In float64: genWeight is float32, and a float32 sum depends on where
    # the chunks split, so a skim and a direct run would disagree in the
    # last digits (about 1e-7).
    sumw = 0.0 if is_data else float(np.sum(np.asarray(events.genWeight,
                                                        dtype=np.float64)))
    overlaid = overlay is not None and not is_data
    # The MC entry number of each event: what its ZeroBias partner follows from.
    entries = np.arange(entry_start, entry_stop) if overlaid else None

    # The prefilter, before the overlay and the clustering: an event no
    # histogram can use costs nothing more.
    if prefilter:
        keep = prefilter_mask(prefilter, sel_defs, events)
        events = events[keep]
        if entries is not None:
            entries = entries[keep]

    # The muon rechits are rebuilt before anything is derived from them.
    # The ZeroBias partner of an event follows from its MC entry number,
    # so the prefilter does not change the pairs.
    if overlaid:
        events = overlay.apply(events, sample, filename, entry_start, entry_stop,
                               entries=entries)
    return events, ChunkCounts(n_read, n_total, sumw)


class SuepProcessor(processor.ProcessorABC):
    """Fill YAML-defined histograms for one sample chunk."""

    def __init__(self, hist_defs, sel_defs, correctors, sample_defs, derive_fn=None,
                 reweighters=None, settings=None, overlay=None, prefilter=""):
        self.hist_defs = hist_defs
        self.sel_defs = sel_defs
        self.correctors = correctors
        self.sample_defs = sample_defs
        self.derive_fn = derive_fn
        self.reweighters = reweighters or {}
        # The resolved columns.yaml.  Pickled to the workers along with the
        # rest of the processor, so a worker cannot run on other settings.
        self.settings = settings
        # The set's overlay.Overlay (overlay.yaml), or None.
        self.overlay = overlay
        # histograms.yaml 'prefilter': an expression over selection names.
        # Only events passing it are processed, so every region applies it
        # on top of its own cuts.
        self.prefilter = prefilter or ""

    def process(self, events):
        dataset = events.metadata["dataset"]
        cfg = self.sample_defs.get(dataset, {})
        is_data = cfg.get("is_data", False)
        group = cfg.get("group", "")

        # A cluster ntuple (suep-skim) is already lumi-masked and overlaid:
        # only the prefilter is applied again.
        ntuple = bool(cfg.get("ntuple", False))
        meta = events.metadata
        lumi_mask = (self._lumi_mask(cfg["lumi_mask"])
                     if cfg.get("lumi_mask") and not ntuple else None)
        events, counts = select_and_overlay(
            events, is_data=is_data, lumi_mask=lumi_mask,
            prefilter=self.prefilter, sel_defs=self.sel_defs,
            overlay=None if ntuple else self.overlay, sample=dataset,
            filename=meta["filename"], entry_start=meta["entrystart"],
            entry_stop=meta["entrystop"])
        n_read, n_total, sumw = counts.n_read, counts.n_total, counts.sumw

        events = prepare_events(events, self.derive_fn, self.settings,
                                self.sel_defs, dataset)

        n = len(events)
        weights = Weights(n, storeIndividual=False)
        if is_data:
            weights.add("genWeight", np.ones(n, dtype=np.float64))
        else:
            weights.add("genWeight", np.asarray(events.genWeight, dtype=np.float64))
        # Corrections and reweights are for simulation, unless one names this
        # sample under 'samples:' (config.weight_concerns).
        apply_corrections(self.correctors, events, dataset, group, is_data, weights)
        apply_reweights(self.reweighters, events, dataset, group, is_data, weights)
        # What a histogram's own 'weight: "@name"' refers to, by the same rule.
        named_weights = {
            **reweight_weights(self.reweighters, dataset, group, is_data),
            **correction_weights(self.correctors, dataset, group, is_data)}

        # A data sample has no simulation truth: its mc_only histograms are
        # not built at all, so the plots show the sample as absent from them
        # rather than as an empty curve.
        hist_defs = self.hist_defs
        if is_data:
            hist_defs = {k: h for k, h in hist_defs.items() if not h.mc_only}
        histograms = build_histograms(hist_defs, [dataset])
        wvec = weights.weight()
        layout: dict = {}
        sel_cache = fill_histograms(histograms, hist_defs, self.sel_defs,
                                    events, dataset, wvec,
                                    named_weights=named_weights, layout=layout)

        cutflow = self._cutflow(events, sel_cache, wvec, n)
        if self.prefilter:
            # 'total' is every event read; 'prefilter' the ones kept.  Every
            # other row counts among the kept events only.  The weighted
            # 'total' is the genWeight sum: corrections and reweights are
            # only evaluated on the kept events.
            total_wtd = float(n_total) if is_data else sumw
            cutflow = {"total": {"raw": int(n_total), "wtd": total_wtd},
                       "prefilter": cutflow.pop("total"), **cutflow}
        if lumi_mask is not None:
            # what the lumi mask removed: 'read' before it, 'total' after
            cutflow = {"read": {"raw": int(n_read), "wtd": float(n_read)}, **cutflow}
        if "overlay" in events.fields:
            cutflow["overlay_zb_reused"] = self._reused_partners(events, wvec)

        return {
            "histograms": histograms,
            "sumw": {dataset: sumw},
            "nevents": {dataset: n_total},
            "cutflow": {dataset: cutflow},
            # Sets, because coffea accumulates them by union across chunks.
            "layout": {"object": {k for k, v in layout.items() if v},
                       "event": {k for k, v in layout.items() if not v}},
        }

    def _lumi_mask(self, mask: str):
        """The coffea LumiMask of a certification JSON, built once per worker."""
        from coffea.lumi_tools import LumiMask

        cache = self.__dict__.setdefault("_lumi_masks", {})
        if mask not in cache:
            cache[mask] = LumiMask(str(lumi_mask_path(mask)))
        lumi_mask = cache[mask]

        def keep(run, lumi):
            return lumi_mask(np.asarray(run, dtype=np.uint32),
                             np.asarray(lumi, dtype=np.uint32))
        return keep

    @staticmethod
    def _reused_partners(events, wvec):
        """Events whose ZeroBias partner is used twice (their MC file outgrew
        its block of ZeroBias files): counted, and warned about."""
        reused = np.asarray(events.overlay.reused, dtype=bool)
        if reused.any():
            print(f"WARNING: overlay: {int(reused.sum())} event(s) of "
                  f"{events.metadata['filename']} reuse a ZeroBias event")
        return {"raw": int(reused.sum()), "wtd": float(wvec[reused].sum())}

    def _cutflow(self, events, sel_cache, wvec, n):
        """Raw and weighted event counts passing each named selection.

        Counts are independent per selection (not sequential).  Object-level
        selections count events with >= 1 passing object.
        """
        cutflow = {"total": {"raw": int(n), "wtd": float(wvec.sum())}}
        for sname, selection in self.sel_defs.items():
            sel = sel_cache.get(sname)
            if sel is None:
                # Already evaluated once as a selection column, so this cannot
                # fail where the fill did not.
                sel = selection_mask(selection, events)
                if isinstance(sel, ak.Array):
                    sel = ak.fill_none(sel, False)
            if isinstance(sel, ak.Array) and sel.ndim > 1:
                sel = ak.any(sel, axis=1)
            mask = np.asarray(sel, dtype=bool)
            cutflow[sname] = {"raw": int(mask.sum()), "wtd": float(wvec[mask].sum())}
        return cutflow

    def postprocess(self, accumulator):
        return accumulator


def _require_overlay_plans(cs, output_dir: Path, todo) -> None:
    """Refuse to process without the run's ZeroBias pairing plans.

    The plans are made beforehand (``suep-overlay-plan``: it opens every pool
    and MC file to count its events).  Every simulated file about to be
    processed must be in its sample's plan: a plan is frozen once made, so a
    file that appeared later is refused here rather than on its first chunk.
    """
    if cs.overlay is None or cs.overlay.zerobias is None:
        return
    simulated = {name: files for name, cfg, files, _, _ in todo
                 if not cfg.get("is_data", False)}
    if simulated:
        source = cs.overlay.zerobias
        require_plans(output_dir, source.pool, source.lumi_mask, simulated,
                      source.event_filters)


def _inputs_mtime(files: list[str], config_dir: Path,
                  extra_paths: tuple = ()) -> float | None:
    """Newest mtime among configs, custom columns, and local input files.

    Returns ``None`` when freshness can't be established (remote/missing
    inputs), in which case the sample is always processed.
    """
    paths = fill_sources(config_dir) + [Path(p) for p in extra_paths]

    newest = 0.0
    for p in paths:
        if p.exists():
            newest = max(newest, p.stat().st_mtime)
    for f in files:
        if "://" in f:
            return None
        try:
            newest = max(newest, os.path.getmtime(f))
        except OSError:
            return None
    return newest


def run_all(
    config_dir: str,
    output_dir: str,
    samples_filter: list[str] | None = None,
    chunk_size: int = 100_000,
    workers: int = 1,
    force: bool = False,
    file_range: tuple[int, int] | None = None,
    part: str | int | None = None,
    file_list: list[str] | None = None,
):
    """Load configs, process each sample through coffea, save per-sample pickles.

    *file_list* replaces the sample's own ``files:`` with an already-resolved
    list of files, and *part* tags the output pickle as
    ``<sample>.part<part>.pkl``; ``suep-submit`` uses the pair to hand each
    array task a frozen shard of one sample (``suep-plot`` sums the part
    pickles back into one sample at load time).  *file_range* is the
    equivalent for a direct ``suep-run``: a ``[start, end)`` slice of the
    resolved file list.
    """
    config_dir = Path(config_dir)
    output_dir = Path(output_dir)
    cs = load_config_set(config_dir, verbose=True)
    hist_defs, sel_defs, corr_defs = cs.histograms, cs.selections, cs.corrections
    reweighters, derive_fn, settings = cs.reweighters, cs.derive_fn, cs.settings
    if reweighters:
        print(f"Loaded {len(reweighters)} reweight(s): {list(reweighters)}")

    errors = static_errors(cs)
    if errors:
        raise SystemExit("ERROR in " + str(config_dir) + ":\n"
                         + "\n".join(f"  {e}" for e in errors))
    for hname, h in hist_defs.items():
        wspec = h.weight or ""
        if not wspec.startswith("@"):
            continue
        name = wspec[1:]
        fill_only = (reweighters[name].fill_only if name in reweighters
                     else bool(corr_defs[name].get("fill_only")))
        if not fill_only:
            print(f"WARNING: histogram '{hname}' uses '{wspec}' which is also applied "
                  f"globally; add 'fill_only: true' to it to avoid double counting")

    sample_defs = select_samples(cs.samples, samples_filter)

    correctors = {}
    if corr_defs:
        # Fatal, like a bad reweight: carrying on without the scale factors
        # would fill histograms that only look right.
        try:
            correctors = build_correctors(corr_defs)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"ERROR: could not load corrections.yaml: "
                             f"{type(e).__name__}: {e}")
        print(f"Loaded {len(correctors)} correction(s): {list(correctors)}")

    remote = (file_list or []) + [s for cfg in sample_defs.values()
                                  for s in file_specs(cfg)]
    if cs.overlay is not None and cs.overlay.zerobias is not None:
        remote += file_specs(pool_definition(cs.overlay.zerobias.pool))
    if any("://" in f for f in remote):
        from .slurm import ensure_proxy
        ensure_proxy(need_seconds=60)

    rw_files = tuple(str(rw.include_path) for rw in reweighters.values()
                     if rw.include_path is not None)
    if workers and workers > 1:
        executor = processor.FuturesExecutor(workers=workers)
    else:
        executor = processor.IterativeExecutor()
    runner = processor.Runner(executor=executor, schema=NanoAODSchema, chunksize=chunk_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Processing {len(sample_defs)} sample(s), {len(hist_defs)} histogram(s)")

    todo = []
    for name, cfg in sample_defs.items():
        # A caller-supplied list is already resolved: no directory walk here,
        # so a shard processes exactly the files it was submitted with.
        if file_list is not None:
            files = list(file_list)
        else:
            if not file_specs(cfg):
                print(f"  WARNING: sample '{name}' has no 'files' entry, skipping")
                continue
            files = resolve_sample_files(cfg)
        tree = cfg.get("tree", "Events")
        if not files:
            print(f"  WARNING: no files resolved for '{name}', skipping")
            continue
        if file_range is not None:
            start, end = file_range
            files = files[start:end]
            if not files:
                print(f"  WARNING: file range {start}:{end} selects no files "
                      f"for '{name}', skipping")
                continue

        out_path = output_dir / output_name(name, part)
        if not force and out_path.exists():
            newest = _inputs_mtime(files, config_dir, rw_files)
            if newest is not None and out_path.stat().st_mtime >= newest:
                print(f"  {name}: up to date, skipping (--force to reprocess)")
                continue
        todo.append((name, cfg, files, tree, out_path))

    # A set reading cluster ntuples (suep-skim) is overlaid already: no
    # plans, no overlay.  Its files' Counts stand in for what was cut away.
    reads_ntuples = ntuple_set_errors(cs)
    ntuple_counts = {}
    if reads_ntuples:
        todo, ntuple_counts = _ntuple_inputs(cs, todo)
        overlay = None
    else:
        # The ZeroBias pairs are fixed before anything is processed, by
        # suep-overlay-plan; every run and array task only reads them.
        _require_overlay_plans(cs, output_dir, todo)
        overlay = overlay_for_run(cs, output_dir)
    proc = SuepProcessor(hist_defs, sel_defs, correctors, sample_defs, derive_fn,
                         reweighters, settings, overlay=overlay,
                         prefilter=cs.prefilter)
    if cs.prefilter:
        print(f"Prefilter: only events passing {cs.prefilter} are processed "
              "(histograms.yaml)")

    # Every expression on the first file of every sample, before any of them
    # is processed: a failure is fatal in the fill, so better all at once now.
    problems = []
    for name, cfg, files, tree, _ in todo:
        problems += [f"  [{name}] {p}" for p in check_expressions(
            files, tree, hist_defs, sel_defs, corr_defs, derive_fn, reweighters,
            settings, sample=name, is_data=cfg.get("is_data", False),
            group=cfg.get("group", ""), overlay=overlay, prefilter=cs.prefilter)]
    if problems:
        raise SystemExit("ERROR: config expressions that do not work (checked on "
                         "the first events of each sample's first file):\n"
                         + "\n".join(problems))

    for name, cfg, files, tree, out_path in todo:
        t0 = time.time()
        if files:
            out = runner({name: files}, proc, treename=tree)
        else:            # an ntuple shard where no event passed the skim
            out = {"histograms": build_histograms(hist_defs, [name]),
                   "sumw": {name: 0.0}, "nevents": {name: 0},
                   "cutflow": {name: {"total": {"raw": 0, "wtd": 0.0}}}}
        if name in ntuple_counts:
            out = _with_ntuple_counts(out, name, ntuple_counts[name])
        elapsed = time.time() - t0
        nev = out.get("nevents", {}).get(name, 0)
        rate = nev / elapsed if elapsed > 0 else 0
        print(f"  {name}: {nev:,} events in {elapsed:.1f}s ({rate:.0f} evt/s)")

        payload = {
            "histograms": out["histograms"],
            "samples": {name: cfg},
            "hist_defs": _with_layout(hist_defs, out.get("layout", {})),
            "sumw": out.get("sumw", {}),
            "nevents": out.get("nevents", {}),
            "cutflow": out.get("cutflow", {}),
        }
        _write_pickle_atomic(out_path, payload)
        print(f"    -> {out_path}")

    print(f"Saved sample file(s) to {output_dir}/")
    return output_dir


def ntuple_set_errors(cs) -> bool:
    """Whether *cs* reads cluster ntuples; exits if it does so inconsistently.

    Every sample or none says ``ntuple: true``, and exactly then columns.yaml
    has ``cached_clusters: true``.
    """
    flags = {name: bool(cfg.get("ntuple", False)) for name, cfg in cs.samples.items()}
    cached = bool(cs.settings is not None and cs.settings.params.get("cached_clusters"))
    if any(flags.values()) and not all(flags.values()):
        raise SystemExit("ERROR: some samples are cluster ntuples and some are not: "
                         f"{[n for n, f in flags.items() if f]} have 'ntuple: true'")
    reads = any(flags.values())
    if reads != cached:
        raise SystemExit(
            f"ERROR in {cs.config_dir}: samples with 'ntuple: true' and columns.yaml "
            "'cached_clusters: true' go together"
            + (" (the samples are ntuples)" if reads else " (no sample is an ntuple)"))
    return reads


def _ntuple_inputs(cs, todo):
    """Check each ntuple sample against how it was made, read its Counts.

    Returns ``(todo, counts)``: *todo* without the files where nothing passed
    the skim (they have no events to read), *counts* the summed ``Counts`` per
    sample plus the skim's prefilter.
    """
    from .skim import provenance_errors, read_counts, read_provenance

    errors, kept, counts = [], [], {}
    for name, cfg, files, tree, out_path in todo:
        provenance = read_provenance(files[0])
        errors += provenance_errors(cs, provenance, name)
        total = {"n_read": 0, "n_total": 0, "sumw": 0.0, "n_kept": 0}
        with_events = []
        for path in files:
            row = read_counts(path)
            for key in total:
                total[key] += row[key]
            if row["n_kept"]:
                with_events.append(path)
        lumi_masked = bool(provenance.get("lumi_mask"))
        counts[name] = {**total, "skim_prefilter": provenance.get("prefilter", ""),
                        "lumi_masked": lumi_masked, "is_data": cfg.get("is_data", False)}
        print(f"  {name}: ntuple of {total['n_total']:,} events, {total['n_kept']:,} "
              f"kept by the skim's prefilter {provenance.get('prefilter')!r}")
        kept.append((name, cfg, with_events, tree, out_path))
    if errors:
        raise SystemExit("ERROR: the cluster ntuples were made with other settings "
                         "than this set's:\n" + "\n".join(f"  {e}" for e in errors))
    return kept, counts


def _with_ntuple_counts(out: dict, name: str, counts: dict) -> dict:
    """Normalise an ntuple sample like its direct run: by the input's events.

    ``sumw`` / ``nevents`` / the cutflow's ``total`` become the Counts of the
    whole input; what the ntuple held is the ``prefilter`` row of a set with a
    prefilter (the same as a direct run when the two prefilters agree), or a
    row ``skim_prefilter`` otherwise.
    """
    cutflow = dict(out.get("cutflow", {}).get(name, {}))
    ntuple_rows = cutflow.pop("total", {"raw": 0, "wtd": 0.0})
    total_wtd = float(counts["n_total"]) if counts["is_data"] else counts["sumw"]
    rows = {}
    if counts["lumi_masked"]:
        rows["read"] = {"raw": counts["n_read"], "wtd": float(counts["n_read"])}
    rows["total"] = {"raw": counts["n_total"], "wtd": total_wtd}
    if "prefilter" not in cutflow:
        rows["skim_prefilter"] = ntuple_rows
    cutflow.pop("read", None)
    out = dict(out)
    out["sumw"] = {name: 0.0 if counts["is_data"] else counts["sumw"]}
    out["nevents"] = {name: counts["n_total"]}
    out["cutflow"] = {name: {**rows, **cutflow}}
    return out


def _with_layout(hist_defs: dict, layout: dict) -> dict:
    """The definitions in flat form, with ``per_object`` as the fill found it.

    This is what the pickle stores (see ``Histogram.to_dict``), so tools that
    read the histograms back (``suep-plot``, ``suep-reweight``) need neither
    the config set nor to re-evaluate anything.  A histogram never filled has
    no ``per_object``.
    """
    per_object = {n: True for n in layout.get("object", ())}
    per_object.update({n: False for n in layout.get("event", ())})
    return {name: ({**h.to_dict(), "per_object": per_object[name]}
                   if name in per_object else h.to_dict())
            for name, h in hist_defs.items()}
