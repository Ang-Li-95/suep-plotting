"""Cluster ntuples (``suep-skim``): run the costly front half once, save it.

A skim reads a config set's samples and runs what ``suep-run`` runs before it
fills anything -- lumi mask, prefilter, ZeroBias overlay, ``derive()`` (JEC,
clustering, isolation, truth) -- through the same
:func:`processor.select_and_overlay`.  It then writes the events as a
NanoAOD-style ROOT file (``n<Coll>`` counters, ``<Coll>_<field>`` branches),
one per input file, so a set whose samples say ``ntuple: true`` reads them
back through NanoAODSchema and fills histograms without clustering again.

Each output file holds three objects:

``Events``      the kept events, minus :data:`DROPPED`;
``Counts``      one row per input file: what was read, before any cut, so
                ``sumw`` and ``nevents`` stay those of the whole input;
``provenance``  a JSON string: the set, its derive() settings, the rechit
                preselection, prefilter, overlay and the input file.

Two kinds of field do not fit NanoAOD's one level of nesting and are handled
here, the only place that knows the layout:

* a doubly-jagged field ``g`` of collection ``C`` (``cscCluster.matchedLLPIdxAll``)
  is written as a per-object count ``C_<g>Count`` and a flat collection
  ``C<NESTED>g`` with one field ``value``; :func:`restore_nested` puts it back;
* event-level derived columns with ``_`` in their name (``n_jet_sel_foriso``)
  are not written: NanoAODSchema would read them as a collection ``n``.  The
  ``cluster_isolation`` step remakes them when the ntuple is read.

Why it is shaped like this: docs/ntuples.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import awkward as ak
import numpy as np

# Collections not written: nothing in the cluster studies reads them, and
# SUEPGenPart alone is 60-70 % of an MDSNano file (its truth is already in
# events.llp and the rechits' llpIdx).  Exact top-level names, then prefixes.
DROPPED = frozenset({
    "SUEPGenPart", "GenPart", "cscSegments", "dtSegments", "PFCand",
    "FatJetPFCand", "TrigObj", "PSWeight", "SubJet", "SubGenJetAK8",
    "GenJetAK8", "TrackGenJetAK4", "SV", "FsrPhoton", "TauProd",
    "LowPtElectron", "boostedTau", "CaloMET", "TrkMET", "DeepMETResolutionTune",
    "DeepMETResponseTune", "FiducialMET", "RawPFMET", "ChsMET",
})
DROPPED_PREFIXES = ("L1", "LHE", "SoftActivityJet")

# The separator of a flattened doubly-jagged field: <Coll>Nested<field>.
NESTED = "Nested"
COUNT_SUFFIX = "Count"

COUNTS_TREE = "Counts"
PROVENANCE = "provenance"
# 2: the rechits carry clusterIdx (their cluster), which the cluster_fields
# step needs; a version-1 ntuple is still read without that step.
NTUPLE_VERSION = 2
READABLE_VERSIONS = (1, 2)


def is_dropped(name: str) -> bool:
    return name in DROPPED or name.startswith(DROPPED_PREFIXES)

# ── events -> branches ────────────────────────────────────────────

def _plain(array):
    """A packed array without NanoEvents behaviours or parameters."""
    return ak.to_packed(ak.without_parameters(array))

def _depth(array) -> int:
    """Levels of lists above the values: 0 per event, 1 per object, 2 nested."""
    return array.ndim - 1

def ntuple_branches(events) -> tuple[dict, list[str]]:
    """``(arrays for uproot, names left out)`` of one chunk of derived events.

    A collection becomes one record array, which uproot writes as
    ``n<Coll>`` + ``<Coll>_<field>`` branches.
    """
    out, skipped = {}, []
    for name in events.fields:
        if is_dropped(name):
            continue
        if "_" in name:
            skipped.append(name)
            continue
        array = events[name]
        fields = ak.fields(array)
        if not fields:
            if _depth(array) > 1:
                raise ValueError(f"skim: '{name}' is nested deeper than NanoAOD allows")
            out[name] = _plain(array)
            continue
        level = _depth(array[fields[0]])
        columns = {}
        for field in fields:
            values = array[field]
            if ak.fields(values):
                raise ValueError(f"skim: {name}.{field} is a record: not written "
                                 "(NanoAOD has no records inside a collection)")
            depth = _depth(values)
            if depth == level:
                columns[field] = _plain(values)
            elif level == 1 and depth == 2:
                columns[field + COUNT_SUFFIX] = _plain(ak.num(values, axis=2))
                out[name + NESTED + field] = ak.zip(
                    {"value": _plain(ak.flatten(values, axis=2))}, depth_limit=2)
            else:
                raise ValueError(f"skim: {name}.{field} is nested {depth} deep "
                                 f"inside a collection {level} deep")
        out[name] = ak.zip(columns, depth_limit=level + 1)
    return out, skipped

def restore_nested(events):
    """Put the doubly-jagged fields :func:`ntuple_branches` flattened back.

    ``events.<Coll><NESTED><field>.value`` and ``events.<Coll>.<field>Count``
    become ``events.<Coll>.<field>`` again, as ``derive()`` made it; events
    with no such collection come back unchanged.
    """
    for flat_name in [f for f in events.fields if NESTED in f]:
        name, field = flat_name.split(NESTED, 1)
        if name not in events.fields:
            continue
        collection = events[name]
        counts = collection[field + COUNT_SUFFIX]
        values = ak.flatten(events[flat_name].value, axis=1)
        inner = ak.unflatten(values, ak.flatten(counts, axis=1))
        nested = ak.unflatten(inner, ak.num(counts, axis=1))
        collection = ak.without_field(collection, field + COUNT_SUFFIX)
        events = ak.with_field(events, ak.with_field(collection, nested, field), name)
        events = ak.without_field(events, flat_name)
    return events

# ── one output file ───────────────────────────────────────────────

def output_basename(input_path: str) -> str:
    """``<input stem>_<8 hex of the full path>.root``: unique within a sample
    even when two CRAB tasks name their files alike, and the same on a rerun."""
    stem = Path(input_path.split("://", 1)[-1]).stem
    digest = hashlib.sha1(input_path.encode()).hexdigest()[:8]
    return f"{stem}_{digest}.root"

def _is_remote(path: str) -> bool:
    return "://" in path

def _split_url(url: str) -> tuple[str, str]:
    scheme, rest = url.split("://", 1)
    host, path = rest.split("/", 1)
    return f"{scheme}://{host}", "/" + path.lstrip("/")

def _exists(path: str) -> bool:
    if not _is_remote(path):
        return Path(path).is_file()
    host, rpath = _split_url(path)
    res = subprocess.run(["xrdfs", host, "stat", rpath], capture_output=True, text=True)
    return res.returncode == 0

def _publish(local: Path, dest: str) -> None:
    """Copy the finished file to *dest* under a temporary name, then rename it.

    A file under its real name is therefore always complete: a rerun can skip
    it, and a reader never sees half of one.  A file that is already there
    (a ``--force`` rerun) is replaced by an EOS atomic upload instead, because
    EOS does not promise to rename onto an existing name: the upload goes to a
    hidden name and is swapped in when it is complete.
    """
    tmp = f"{dest}.tmp.{os.getpid()}"
    if not _is_remote(dest):
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, tmp)
        os.replace(tmp, dest)
        return
    if _exists(dest):
        subprocess.run(["xrdcp", "--force", "--silent", "--retry", "3", str(local),
                        f"{dest}?eos.atomic=1"], check=True)
        return
    host, rpath = _split_url(dest)
    subprocess.run(["xrdfs", host, "mkdir", "-p", str(Path(rpath).parent)],
                   check=True, capture_output=True)
    subprocess.run(["xrdcp", "--force", "--silent", "--retry", "3", str(local), tmp],
                   check=True)
    res = subprocess.run(["xrdfs", host, "mv", _split_url(tmp)[1], rpath],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"xrdfs mv {tmp} -> {dest} failed: {res.stderr.strip()}")


def read_counts(path: str) -> dict:
    """The ``Counts`` row of one ntuple file, as plain numbers."""
    import uproot

    with uproot.open(path) as f:
        arrays = f[COUNTS_TREE].arrays(library="np")
    return {k: (float(v.sum()) if v.dtype.kind == "f" else int(v.sum()))
            for k, v in arrays.items()}


def read_provenance(path: str) -> dict:
    import uproot

    with uproot.open(path) as f:
        return json.loads(str(f[PROVENANCE]))


# ── what the ntuple was made with ─────────────────────────────────


def provenance_record(cs, cfg: dict, input_path: str, run_dir: Path) -> dict:
    """What a reader must agree with, and where the file came from."""
    from custom.helpers import CLUSTER_HIT_SELECTIONS

    from .status import config_fingerprint

    overlay = None
    if cs.overlay is not None:
        overlay = json.loads(json.dumps(cs.overlay, default=_jsonable))
        pool_json = run_dir / "overlay" / "pool.json"
        if pool_json.is_file():
            overlay["seed"] = json.loads(pool_json.read_text()).get("seed")
    rechit_selections = {name: cs.selections[name].expression
                         for name in CLUSTER_HIT_SELECTIONS.values()
                         if name in cs.selections}
    from custom.clustering import _CSC_PLANES_FILE
    planes_sha1 = (hashlib.sha1(_CSC_PLANES_FILE.read_bytes()).hexdigest()[:12]
                   if _CSC_PLANES_FILE.is_file() else None)
    return {
        "version": NTUPLE_VERSION,
        "config_dir": str(Path(cs.config_dir).resolve()),
        "fingerprint": config_fingerprint(cs.config_dir),
        "git": _git_commit(),
        "parameters": dict(cs.settings.params),
        "steps": list(cs.settings.steps),
        "rechit_selections": rechit_selections,
        # Which CSC layer-plane table the depth fields were made with.
        "csc_layer_planes_sha1": planes_sha1,
        "prefilter": cs.prefilter,
        "lumi_mask": cfg.get("lumi_mask"),
        "overlay": overlay,
        "input": input_path,
        "dropped": sorted(DROPPED) + [p + "*" for p in DROPPED_PREFIXES],
        "made": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _jsonable(obj):
    from dataclasses import asdict, is_dataclass

    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON: {type(obj).__name__}")


def _git_commit() -> str:
    from .config import REPO_ROOT

    res = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                            "--untracked-files=no"], capture_output=True, text=True)
    return res.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


# Parameters a reader may set differently: cached_clusters is what makes it a
# reader.  Everything else changes what the clusters are.
READER_ONLY_PARAMETERS = ("cached_clusters",)


def provenance_errors(cs, provenance: dict, sample: str) -> list[str]:
    """How the reading set *cs* disagrees with how *sample*'s ntuple was made."""
    from custom.helpers import CLUSTER_HIT_SELECTIONS

    where = f"sample '{sample}' (ntuple made with {provenance.get('config_dir')})"
    errors = []
    if provenance.get("version") not in READABLE_VERSIONS:
        errors.append(f"{where}: ntuple version {provenance.get('version')}, "
                      f"this code reads {list(READABLE_VERSIONS)}")
    elif (provenance.get("version") < 2
          and "cluster_fields" in cs.settings.steps):
        errors.append(f"{where}: ntuple version {provenance.get('version')} has "
                      "no rechit clusterIdx, which the cluster_fields step needs "
                      "(re-skim, or drop the step)")
    mine = {k: v for k, v in cs.settings.params.items()
            if k not in READER_ONLY_PARAMETERS}
    theirs = {k: v for k, v in provenance.get("parameters", {}).items()
              if k not in READER_ONLY_PARAMETERS}
    # JSON made the tuples lists.
    mine = json.loads(json.dumps(mine, default=_jsonable))
    for key in sorted(set(mine) | set(theirs)):
        if mine.get(key) != theirs.get(key):
            errors.append(f"{where}: columns.yaml {key} is {mine.get(key)!r} here, "
                          f"{theirs.get(key)!r} in the ntuple")
    recorded = provenance.get("rechit_selections", {})
    for name in CLUSTER_HIT_SELECTIONS.values():
        here = cs.selections[name].expression if name in cs.selections else None
        if here != recorded.get(name):
            errors.append(f"{where}: selections.yaml {name} is {here!r} here, "
                          f"{recorded.get(name)!r} in the ntuple (the clusters were "
                          "built on the rechits it kept; re-skim to change it)")
    return errors


# ── the skim of one input file ────────────────────────────────────


def _lumi_mask_fn(mask: str):
    from coffea.lumi_tools import LumiMask

    from .inputs import lumi_mask_path

    lumi = LumiMask(str(lumi_mask_path(mask)))
    return lambda run, ls: lumi(np.asarray(run, dtype=np.uint32),
                                np.asarray(ls, dtype=np.uint32))


def _num_entries(path: str, tree: str) -> int:
    import uproot

    with uproot.open(path) as f:
        return f[tree].num_entries


def skim_file(cs, overlay, sample: str, cfg: dict, input_path: str, dest: str,
              run_dir: Path, chunk_size: int, tree: str = "Events") -> dict:
    """Skim one input file into *dest*; return its counts."""
    import uproot
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

    from .processor import select_and_overlay

    is_data = cfg.get("is_data", False)
    lumi_mask = _lumi_mask_fn(cfg["lumi_mask"]) if cfg.get("lumi_mask") else None
    n_entries = _num_entries(input_path, tree)
    totals = {"n_read": 0, "n_total": 0, "sumw": 0.0, "n_kept": 0}
    skipped: set[str] = set()
    t0 = time.time()

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmpdir:
        local = Path(tmpdir) / Path(dest).name
        with uproot.recreate(local) as out:
            events_tree = None
            for start in range(0, n_entries, chunk_size):
                stop = min(start + chunk_size, n_entries)
                events = NanoEventsFactory.from_root(
                    {input_path: tree}, mode="virtual", schemaclass=NanoAODSchema,
                    entry_start=start, entry_stop=stop,
                    metadata={"dataset": sample, "filename": input_path}).events()
                events, counts = select_and_overlay(
                    events, is_data=is_data, lumi_mask=lumi_mask,
                    prefilter=cs.prefilter, sel_defs=cs.selections, overlay=overlay,
                    sample=sample, filename=input_path, entry_start=start,
                    entry_stop=stop)
                totals["n_read"] += counts.n_read
                totals["n_total"] += counts.n_total
                totals["sumw"] += counts.sumw
                if len(events) == 0:
                    continue
                if cs.derive_fn is not None:
                    events = cs.derive_fn(events, cs.settings, cs.selections)
                branches, left_out = ntuple_branches(events)
                skipped.update(left_out)
                if events_tree is None:
                    # mktree: a TTree.  Plain assignment of a dict would make
                    # an RNTuple in uproot >= 5.7, which older ROOT cannot read.
                    events_tree = out.mktree("Events", {k: v.type.content
                                                        for k, v in branches.items()})
                events_tree.extend(branches)
                totals["n_kept"] += len(events)
            if events_tree is None:
                # Nothing passed: an empty tree still says so, and Counts
                # still carries the file's sumw.
                print(f"    no event of {input_path} passes the prefilter")
            counts = {
                "n_read": np.array([totals["n_read"]], dtype=np.int64),
                "n_total": np.array([totals["n_total"]], dtype=np.int64),
                "sumw": np.array([totals["sumw"]], dtype=np.float64),
                "n_kept": np.array([totals["n_kept"]], dtype=np.int64)}
            out.mktree(COUNTS_TREE, {k: v.dtype for k, v in counts.items()}).extend(counts)
            out[PROVENANCE] = json.dumps(provenance_record(cs, cfg, input_path, run_dir))
        size = local.stat().st_size
        _publish(local, dest)

    if skipped:
        print(f"    not written (remade on reading): {sorted(skipped)}")
    dt = time.time() - t0
    print(f"    {input_path}\n      -> {dest}: {totals['n_kept']}/{totals['n_read']} "
          f"events, {size / 1e6:.1f} MB "
          f"({size / max(totals['n_kept'], 1) / 1e3:.2f} kB/event), {dt:.0f} s")
    return {**totals, "input": input_path, "output": dest, "bytes": size,
            "seconds": dt}


# ── suep-skim ─────────────────────────────────────────────────────


def run_skim(config_dir: str, output_dir: str, ntuple_dir: str,
             samples_filter: list[str] | None = None, chunk_size: int = 10_000,
             file_list: list[str] | None = None, part=None,
             file_range: tuple[int, int] | None = None, force: bool = False):
    """Skim every file of the selected samples into ``<ntuple_dir>/<sample>/``.

    *output_dir* is the run directory: it holds the overlay plans, the Slurm
    work area and, per task, a manifest ``<sample>[.part<k>].pkl`` (the name
    ``suep-status`` looks for) listing the files written and their counts.
    A file already at its destination is not redone unless *force*.
    """
    from .checks import static_errors
    from .configset import load_config_set
    from .inputs import file_specs, resolve_sample_files, select_samples
    from .overlay import overlay_for_run
    from .overlay_pool import pool_definition, require_plans
    from .processor import _write_pickle_atomic
    from .status import output_name

    output_dir = Path(output_dir)
    cs = load_config_set(config_dir, verbose=True)
    errors = static_errors(cs)
    if errors:
        raise SystemExit("ERROR in " + str(config_dir) + ":\n"
                         + "\n".join(f"  {e}" for e in errors))
    if any(cfg.get("ntuple") for cfg in cs.samples.values()):
        raise SystemExit(f"ERROR: {config_dir} reads ntuples already: skim the set "
                         "that made them")
    if cs.settings.params.get("cached_clusters"):
        raise SystemExit(f"ERROR: {config_dir} has cached_clusters: true, so it "
                         "clusters nothing: skim the set that clusters")
    samples = select_samples(cs.samples, samples_filter)

    remote = (file_list or []) + [s for cfg in samples.values() for s in file_specs(cfg)]
    remote.append(ntuple_dir)
    if cs.overlay is not None and cs.overlay.zerobias is not None:
        remote += file_specs(pool_definition(cs.overlay.zerobias.pool))
    if any("://" in f for f in remote):
        from .slurm import ensure_proxy
        ensure_proxy(need_seconds=60)

    todo = {}
    for name, cfg in samples.items():
        files = list(file_list) if file_list is not None else resolve_sample_files(cfg)
        if file_range is not None:
            files = files[file_range[0]:file_range[1]]
        if files:
            todo[name] = files
    if cs.overlay is not None and cs.overlay.zerobias is not None:
        source = cs.overlay.zerobias
        simulated = {n: f for n, f in todo.items()
                     if not samples[n].get("is_data", False)}
        if simulated:
            require_plans(output_dir, source.pool, source.lumi_mask, simulated,
                          source.event_filters)
    overlay = overlay_for_run(cs, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, files in todo.items():
        cfg = samples[name]
        tree = cfg.get("tree", "Events")
        print(f"  {name}: {len(files)} file(s) -> {ntuple_dir.rstrip('/')}/{name}/")
        written = []
        for path in files:
            dest = f"{ntuple_dir.rstrip('/')}/{name}/{output_basename(path)}"
            if not force and _exists(dest):
                print(f"    {dest}: exists, kept (--force to redo)")
                written.append({**read_counts(dest), "input": path, "output": dest,
                                "reused": True})
                continue
            written.append(skim_file(cs, overlay, name, cfg, path, dest, output_dir,
                                     chunk_size, tree))
        manifest = {"skim": {"sample": name, "config_dir": str(config_dir),
                             "ntuple_dir": ntuple_dir, "files": written}}
        _write_pickle_atomic(output_dir / output_name(name, part), manifest)
    print(f"Skimmed into {ntuple_dir}")
