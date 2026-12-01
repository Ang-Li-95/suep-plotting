"""Which ZeroBias event each simulated event is overlaid with.

The pairing is decided before any event is processed and frozen in the run
directory, so that independent Slurm tasks, chunks and resubmissions never
use one ZeroBias event twice within a sample, and a run can be repeated:

``<run>/overlay/pool.json``
    the pool: its files (sorted), how many events of each the lumi mask
    certifies, the run's seed, the lumi mask
``<run>/overlay/<sample>.json``
    the sample's MC files with their entries, the sample's order of the pool
    files, and each MC file's range in the resulting stream of events

How a pair is made (docs/design-notes.md, "The ZeroBias overlay"):

1. Per sample, the P pool files are shuffled (seed: run seed and sample
   name).  Read in that order, with the certified entries of each file
   shuffled by a seeded hash, they form one stream S of every certified
   ZeroBias event, each once.
2. The MC files get consecutive, disjoint ranges of S, each as long as the
   file has entries: no two MC events of a sample share a ZeroBias event.
3. MC entry j of file g is paired with S[start_g + j].  j is the entry number
   in the MC file, so chunk size, task order and resubmission cannot change
   a pair.  Only if the sample has more events than the pool certifies are
   the ranges shortened (in proportion) and wrapped around; those events are
   flagged as reused.

The ranges need two counts nobody stores: the certified events of every pool
file and the entries of every MC file.  :func:`make_plans` counts them
(``suep-overlay-plan``), in parallel and cached, since files do not change.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import awkward as ak
import numpy as np

PLAN_DIR_NAME = "overlay"
POOL_FILE = "pool.json"
PLAN_VERSION = 2
# Entries read from a ZeroBias file at a time: the shuffled stream needs
# events from all over a file, and reading it in steps bounds the memory.
READ_STEP = 5000
EVENT_ID_BRANCHES = ("run", "luminosityBlock", "event")
DEFAULT_CACHE_DIR = Path("~/.cache/suep-plotting/overlay")
# Counting the events of the pool and MC files (the census): files per task
# handed to a counting process, and threads in each to wait on xrootd.
COUNT_IN_PROCESSES = True
COUNT_BATCH = 200
THREADS_PER_PROCESS = 4
MAKE_PLANS_HINT = ("make them first, on a compute node: python -m suep_plot.cli "
                   "overlay-plan -c <set> -o <run dir> (docs/overlay.md)")


@dataclass(frozen=True)
class PoolPlan:
    """``pool.json``: the ZeroBias files of a run and their certified events."""

    name: str                  # the datasets.yaml entry
    lumi_mask: str             # as overlay.yaml gives it
    lumi_mask_sha256: str
    seed: int                  # drawn from the clock when the run's plan is made
    files: tuple[str, ...]
    certified: tuple[int, ...]  # events of each file the lumi mask certifies
    # Flag branches the certified events must also pass (overlay.yaml
    # zerobias.event_filters); 'certified' counts only those that do.
    event_filters: tuple[str, ...] = ()


@dataclass(frozen=True)
class SamplePlan:
    """``<sample>.json``: each MC file of a sample and its range of the stream."""

    sample: str
    mc_files: tuple[str, ...]
    entries: tuple[int, ...]    # per MC file
    order: tuple[int, ...]      # pool indices, in the sample's stream order
    starts: tuple[int, ...]     # per MC file: where its range of the stream starts
    lengths: tuple[int, ...]    # per MC file: how many stream events it owns

    def range_of(self, mc_file: str) -> tuple[int, int]:
        """(start, length) of *mc_file*'s range of the stream."""
        try:
            g = self.mc_files.index(mc_file)
        except ValueError:
            raise ValueError(
                f"overlay: {mc_file} is not in the frozen pairing plan of sample "
                f"'{self.sample}'.  The plan lists the files the run was set up "
                "with; process this file in a new output directory.") from None
        return self.starts[g], self.lengths[g]


# ── making and reading the plans ──────────────────────────────────


def plan_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / PLAN_DIR_NAME


def make_plans(run_dir, pool_name: str, lumi_mask: str,
               sample_files: dict[str, list[str]], *, workers: int = 16,
               cache_dir: str | Path | None = None, event_filters=()) -> None:
    """Make the run's pool plan and one plan per sample, unless they exist.

    An existing plan is kept as it is (that is what keeps a resubmission on
    the same pairs); it must have been made for the same pool, lumi mask and
    *event_filters* (flag branches a ZeroBias event must pass to be used).
    *sample_files* maps each simulated sample to its sorted file list.  Every
    pool and MC file is opened once to count its events (*workers*
    processes); the counts are cached in *cache_dir*.
    """
    directory = plan_dir(run_dir)
    cache = Path(cache_dir or DEFAULT_CACHE_DIR).expanduser()
    pool = _ensure_pool(directory, pool_name, lumi_mask, workers, cache,
                        tuple(event_filters))
    for sample, files in sample_files.items():
        path = directory / f"{sample}.json"
        if path.exists():
            print(f"Overlay: {sample}: plan exists, kept")
            continue
        print(f"Overlay: {sample}: counting the entries of {len(files)} MC file(s) ...")
        entries = cached_counts(cache / "mc_entries.json.gz", files, count_entries,
                                workers, what="MC file")
        plan = build_sample_plan(sample, files, entries, pool)
        _write_once(path, _to_json(plan))
        used = sum(plan.lengths)
        print(f"Overlay: {sample}: {sum(entries):,} events, {used:,} of the pool's "
              f"{sum(pool.certified):,} usable ZeroBias events assigned")


def require_plans(run_dir, pool_name: str, lumi_mask: str,
                  sample_files: dict[str, list[str]], event_filters=()) -> None:
    """Refuse to process unless the plans exist, match overlay.yaml, and list
    every file about to be processed."""
    directory = plan_dir(run_dir)
    pool = load_pool(directory)
    _check_pool_matches(pool, directory, pool_name, lumi_mask, tuple(event_filters))
    for sample, files in sample_files.items():
        plan = load_sample_plan(directory, sample)
        try:
            for path in files:
                plan.range_of(path)
        except ValueError as e:
            raise SystemExit(f"ERROR: {e}") from None


def load_pool(directory: Path) -> PoolPlan:
    path = Path(directory) / POOL_FILE
    if not path.exists():
        raise SystemExit(f"ERROR: no ZeroBias overlay plan in {directory}: "
                         f"{MAKE_PLANS_HINT}")
    raw = json.loads(path.read_text())
    if raw.get("version") != PLAN_VERSION:
        raise SystemExit(f"ERROR: the overlay plan in {directory} was made by an "
                         "older version of the overlay (blocks of whole files); "
                         "use a new output directory")
    return PoolPlan(raw["name"], raw["lumi_mask"], raw["lumi_mask_sha256"], raw["seed"],
                    tuple(raw["files"]), tuple(raw["certified"]),
                    tuple(raw.get("event_filters", ())))


def load_sample_plan(directory: Path, sample: str) -> SamplePlan:
    path = Path(directory) / f"{sample}.json"
    if not path.exists():
        raise SystemExit(f"ERROR: no ZeroBias overlay plan for sample '{sample}' in "
                         f"{directory}: {MAKE_PLANS_HINT}")
    raw = json.loads(path.read_text())
    if raw.get("version") != PLAN_VERSION:
        raise SystemExit(f"ERROR: the overlay plan {path} was made by an older "
                         "version of the overlay; use a new output directory")
    return SamplePlan(raw["sample"], *(tuple(raw[key]) for key in
                                       ("mc_files", "entries", "order", "starts",
                                        "lengths")))


def build_sample_plan(sample: str, mc_files: list[str], entries: list[int],
                      pool: PoolPlan) -> SamplePlan:
    """The sample's stream order and one range of it per MC file (module doc)."""
    entries = np.asarray(entries, dtype=np.int64)
    available = int(sum(pool.certified))
    if available == 0:
        raise SystemExit(f"ERROR: overlay: the ZeroBias pool '{pool.name}' has no "
                         "event the lumi mask certifies")
    needed = int(entries.sum())
    if needed <= available:
        lengths = entries
    else:
        # Not enough: every file gets the same fraction, and wraps around.
        lengths = entries * available // needed
        print(f"  WARNING: overlay: sample '{sample}' has {needed:,} events but the "
              f"pool certifies {available:,}: about {1 - available / needed:.0%} of "
              "its events will get a reused partner (flagged)")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    rng = np.random.default_rng(_sample_seed(pool.seed, sample))
    order = rng.permutation(len(pool.files))
    return SamplePlan(sample, tuple(mc_files), tuple(int(n) for n in entries),
                      tuple(int(i) for i in order), tuple(int(s) for s in starts),
                      tuple(int(n) for n in lengths))


def pool_definition(name: str) -> dict:
    """The pool's entry in datasets.yaml."""
    from .config import REPO_ROOT, load_config_file

    registry = load_config_file(REPO_ROOT / "datasets.yaml")
    if name not in registry:
        raise SystemExit(f"ERROR: overlay: ZeroBias pool '{name}' is not in "
                         "datasets.yaml")
    return registry[name]


def _ensure_pool(directory: Path, pool_name: str, lumi_mask: str, workers: int,
                 cache: Path, event_filters: tuple[str, ...] = ()) -> PoolPlan:
    from .inputs import lumi_mask_path, resolve_sample_files

    if (directory / POOL_FILE).exists():
        pool = load_pool(directory)
        _check_pool_matches(pool, directory, pool_name, lumi_mask, event_filters)
        return pool

    mask_file = lumi_mask_path(lumi_mask)
    mask_sha = _sha256(mask_file)
    print(f"Overlay: listing the ZeroBias pool '{pool_name}' ...")
    files = resolve_sample_files(pool_definition(pool_name))
    if not files:
        raise SystemExit(f"ERROR: overlay: the ZeroBias pool '{pool_name}' has no files")
    what = "certified" + (f" events passing {len(event_filters)} filter(s)"
                          if event_filters else " events")
    print(f"Overlay: counting the {what} of {len(files)} ZeroBias file(s) ...")
    counter = _CertifiedCounter(str(mask_file), event_filters)
    # The counts depend on the mask and on the filters: one cache per pair.
    key = mask_sha[:16]
    if event_filters:
        key += "_" + hashlib.sha256("&".join(event_filters).encode()).hexdigest()[:8]
    certified = cached_counts(cache / f"pool_certified_{key}.json.gz", files,
                              counter, workers, what="ZeroBias file", unreadable_is_zero=True)
    pool = PoolPlan(pool_name, str(lumi_mask), mask_sha, time.time_ns(), tuple(files),
                    tuple(certified), event_filters)
    raw = _write_once(directory / POOL_FILE, {"version": PLAN_VERSION, **asdict(pool)})
    print(f"Overlay: {len(files)} ZeroBias files, {sum(raw['certified']):,} {what}, "
          f"seed {raw['seed']}, plans in {directory}")
    return load_pool(directory)


def _check_pool_matches(pool: PoolPlan, directory: Path, pool_name: str,
                        lumi_mask: str, event_filters: tuple[str, ...] = ()) -> None:
    from .inputs import lumi_mask_path

    if tuple(pool.event_filters) != tuple(event_filters):
        raise SystemExit(
            f"ERROR: the overlay plan in {directory} was made with the ZeroBias "
            f"event filters {list(pool.event_filters)}; overlay.yaml now says "
            f"{list(event_filters)}.  Use a new output directory.")

    if (pool.name, pool.lumi_mask_sha256) != (pool_name, _sha256(lumi_mask_path(lumi_mask))):
        raise SystemExit(
            f"ERROR: the overlay plan in {directory} was made for pool "
            f"'{pool.name}' with lumi mask {pool.lumi_mask}; overlay.yaml now "
            f"says '{pool_name}' with {lumi_mask}.  Use a new output directory.")


def _write_once(path: Path, payload: dict) -> dict:
    """Write *path* unless it exists; return what is on disk.

    Hard-linking a complete temporary file is atomic and fails when the
    target exists, so two runs starting together agree on one plan.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload))
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return json.loads(path.read_text())


def _to_json(plan: SamplePlan) -> dict:
    return {"version": PLAN_VERSION, "sample": plan.sample,
            **{key: list(getattr(plan, key)) for key in
               ("mc_files", "entries", "order", "starts", "lengths")}}


def _sample_seed(seed: int, sample: str) -> int:
    digest = hashlib.sha256(f"{seed}:{sample}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ── counting events (the census) ──────────────────────────────────


def count_entries(path: str) -> int:
    """Entries of the Events tree of one file."""
    import uproot

    with uproot.open(path) as root_file:
        return int(root_file["Events"].num_entries)


def certified_entries(path: str, mask, event_filters=()) -> np.ndarray:
    """The entries of one file whose lumi section *mask* certifies and that
    pass every flag branch of *event_filters*, ascending.

    A file without one of the flag branches is an error, naming it.
    """
    import uproot

    with uproot.open(path) as root_file:
        tree = root_file["Events"]
        missing = [f for f in event_filters if f not in tree.keys()]
        if missing:
            raise ValueError(f"overlay: {path} has no branch {', '.join(missing)} "
                             "(zerobias.event_filters of overlay.yaml)")
        ids = tree.arrays(["run", "luminosityBlock", *event_filters], library="np")
    keep = mask(ids["run"].astype(np.uint32), ids["luminosityBlock"].astype(np.uint32))
    for name in event_filters:
        keep = keep & ids[name].astype(bool)
    return np.flatnonzero(keep)


class _CertifiedCounter:
    """count(path) = certified events of a file.

    Picklable for the counting processes: it carries the mask's path, and
    each process builds its LumiMask once, on its first file.
    """

    def __init__(self, mask_file: str, event_filters=()):
        self.mask_file = mask_file
        self.event_filters = tuple(event_filters)
        self._mask = None

    def __getstate__(self):
        return {"mask_file": self.mask_file, "event_filters": self.event_filters,
                "_mask": None}

    def __call__(self, path: str) -> int:
        if self._mask is None:
            from coffea.lumi_tools import LumiMask

            self._mask = LumiMask(self.mask_file)
        return len(certified_entries(path, self._mask, self.event_filters))


def cached_counts(cache_file: Path, paths: list[str], count, workers: int, *,
                  what: str, unreadable_is_zero: bool = False) -> list[int]:
    """``count(path)`` for every path, from *cache_file* where known.

    Files do not change once written, so a count is computed once per file
    and kept.  A file that cannot be read after a retry is fatal, or, with
    *unreadable_is_zero*, counted as 0 (never picked) and reported; it is not
    cached, so the next plan tries it again.
    """
    known = _read_cache(cache_file)
    missing = [p for p in dict.fromkeys(paths) if p not in known]
    if missing:
        print(f"  {len(paths) - len(missing)} known, {len(missing)} to open "
              f"({workers} at a time)")
        found, failed = _count_all(missing, count, workers)
        if failed:
            retried, failed = _count_all(failed, count, workers)
            found.update(retried)
        known.update(found)
        _write_cache(cache_file, known)
        if failed:
            listing = "\n    ".join(failed[:10])
            more = f"\n    ... and {len(failed) - 10} more" if len(failed) > 10 else ""
            message = (f"{len(failed)} {what}(s) could not be read:\n    "
                       f"{listing}{more}")
            if not unreadable_is_zero:
                raise SystemExit(f"ERROR: overlay: {message}")
            print(f"  WARNING: overlay: {message}\n  They are counted as having "
                  "no certified event, so none of their events is picked.")
    return [known.get(p, 0) for p in paths]


def _count_all(paths: list[str], count, workers: int) -> tuple[dict, list]:
    """Run *count* on every path, *workers* at a time; (counts, failed paths).

    Opening a file is mostly uproot parsing its header in Python, which holds
    the GIL, so threads share one core: the counting runs in processes
    (spawned, so no xrootd client state is forked), each with a few threads
    to wait on xrootd.  COUNT_IN_PROCESSES = False keeps it in this process
    (the tests, whose stand-in counters are not importable).
    """
    found, failed = {}, []
    batches = [paths[i:i + COUNT_BATCH] for i in range(0, len(paths), COUNT_BATCH)]
    done, step = 0, max(len(paths) // 20, 1)

    def collect(results):
        nonlocal done
        for path, n in results:
            if n is None:
                failed.append(path)
            else:
                found[path] = n
            done += 1
            if done % step == 0 or done == len(paths):
                print(f"    {done}/{len(paths)}", flush=True)

    if not COUNT_IN_PROCESSES:
        for batch in batches:
            collect(_count_batch(batch, count, max(workers, 1)))
        return found, failed

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(workers, 1), mp_context=context) as pool:
        futures = [pool.submit(_count_batch, batch, count, THREADS_PER_PROCESS)
                   for batch in batches]
        for future in as_completed(futures):
            collect(future.result())
    return found, failed


def _count_batch(paths: list[str], count, threads: int) -> list[tuple[str, int | None]]:
    def one(path):
        try:
            return path, int(count(path))
        except Exception:  # noqa: BLE001 - collected and reported
            return path, None

    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(one, paths))


def _read_cache(path: Path) -> dict:
    try:
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        print(f"  WARNING: overlay: unreadable count cache {path}, recounting")
        return {}


def _write_cache(path: Path, counts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with gzip.open(tmp, "wt") as handle:
        json.dump(counts, handle)
    os.replace(tmp, path)


# ── picking the partners of a chunk ───────────────────────────────


class ZeroBiasPicker:
    """Reads the ZeroBias partners of a chunk of simulated events.

    Loads the run's plans lazily, so the object pickled to every worker is
    small; each worker caches the plans, the lumi mask and the certified,
    shuffled entry list of every ZeroBias file it has opened.
    """

    def __init__(self, directory: Path | None, collections: tuple[str, ...]):
        self.directory = None if directory is None else Path(directory)
        # The ZeroBias collections to read, besides run/lumi/event.
        self.collections = tuple(collections)
        self._pool: PoolPlan | None = None
        self._plans: dict[str, SamplePlan] = {}
        self._stream_ends: dict[str, np.ndarray] = {}
        self._certified: dict[int, np.ndarray] = {}
        self._lumi_mask = None

    @classmethod
    def in_memory(cls, pool: PoolPlan, plans: dict[str, SamplePlan],
                  collections: tuple[str, ...]) -> "ZeroBiasPicker":
        """A picker on plans that live nowhere on disk (``suep-config check``)."""
        picker = cls(None, collections)
        picker._pool, picker._plans = pool, dict(plans)
        return picker

    def __getstate__(self):
        state = dict(self.__dict__)
        if self.directory is not None:   # the workers reload from disk
            state.update(_pool=None, _plans={}, _stream_ends={}, _certified={})
        state["_lumi_mask"] = None       # coffea's LumiMask is rebuilt per worker
        return state

    def pick(self, sample: str, mc_file: str, entry_start: int = 0,
             entry_stop: int = 0, entries=None):
        """ZeroBias partners of MC entries [entry_start, entry_stop) of *mc_file*.

        *entries*, when given, replaces the range: the MC entry numbers of the
        events to pair, in order (what is left of a chunk after a pre-filter).
        An event's partner depends only on its entry number, so a filtered
        event gets the same partner as without the filter.

        Returns the partner events (``run``, ``luminosityBlock``, ``event`` and
        the collections) in MC entry order, and per event whether its partner
        is reused because the file's range ran out.
        """
        plan = self._sample_plan(sample)
        start, length = plan.range_of(mc_file)
        if length == 0:
            raise ValueError(f"overlay: no ZeroBias event is assigned to {mc_file}")
        if entries is None:
            j = np.arange(entry_start, entry_stop)
        else:
            j = np.asarray(entries, dtype=np.int64)
        if not len(j):
            # Nothing to pair, but the caller still needs the partners' fields:
            # read the file's first partner and keep none of it.
            partners, _ = self.pick(sample, mc_file, 0, 1)
            return partners[:0], np.zeros(0, dtype=bool)
        reused = j >= length
        positions = start + j % length

        order = np.asarray(plan.order)
        ends = self._ends(sample)
        slot = np.searchsorted(ends, positions, side="right")
        counts = np.asarray(self._pool_plan().certified)[order]
        offset = positions - (ends[slot] - counts[slot])

        pieces, rows = [], []
        for file_slot in np.unique(slot):
            in_file = np.flatnonzero(slot == file_slot)
            pool_index = int(order[file_slot])
            entries = self._certified_entries(pool_index)[offset[in_file]]
            pieces.append(self._read(pool_index, entries))
            rows.append(in_file)
        partners = ak.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        return partners[np.argsort(np.concatenate(rows))], reused

    # -- cached state of one worker --

    def _pool_plan(self) -> PoolPlan:
        if self._pool is None:
            self._pool = load_pool(self.directory)
        return self._pool

    def _sample_plan(self, sample: str) -> SamplePlan:
        if sample not in self._plans:
            if self.directory is None:
                raise ValueError(f"overlay: no pairing plan for sample '{sample}'")
            self._plans[sample] = load_sample_plan(self.directory, sample)
        return self._plans[sample]

    def _ends(self, sample: str) -> np.ndarray:
        """Where each file of the sample's stream ends (cumulative events)."""
        if sample not in self._stream_ends:
            order = np.asarray(self._sample_plan(sample).order)
            counts = np.asarray(self._pool_plan().certified, dtype=np.int64)[order]
            self._stream_ends[sample] = np.cumsum(counts)
        return self._stream_ends[sample]

    def _mask(self):
        if self._lumi_mask is None:
            from coffea.lumi_tools import LumiMask

            from .inputs import lumi_mask_path

            self._lumi_mask = LumiMask(str(lumi_mask_path(self._pool_plan().lumi_mask)))
        return self._lumi_mask

    def _certified_entries(self, pool_index: int) -> np.ndarray:
        """The entries of one pool file the lumi mask certifies, in stream order."""
        if pool_index not in self._certified:
            pool = self._pool_plan()
            path = pool.files[pool_index]
            certified = certified_entries(path, self._mask(), pool.event_filters)
            if len(certified) != pool.certified[pool_index]:
                raise ValueError(
                    f"overlay: {path} has {len(certified)} certified events, but the "
                    f"plan counted {pool.certified[pool_index]}: the file changed "
                    "since the plan was made; use a new output directory")
            self._certified[pool_index] = shuffle_entries(certified, pool.seed, pool_index)
        return self._certified[pool_index]

    def _read(self, pool_index: int, entries: np.ndarray):
        """The events at *entries* (any order, repeats allowed) of one pool file."""
        import uproot

        path = self._pool_plan().files[pool_index]
        branches = [*EVENT_ID_BRANCHES, *(f"{c}_*" for c in self.collections)]
        pieces, rows = [], []
        with uproot.open(path) as root_file:
            tree = root_file["Events"]
            for start in range(0, tree.num_entries, READ_STEP):
                stop = min(start + READ_STEP, tree.num_entries)
                in_step = np.flatnonzero((entries >= start) & (entries < stop))
                if not len(in_step):
                    continue
                arrays = tree.arrays(filter_name=branches, entry_start=start,
                                     entry_stop=stop)
                pieces.append(arrays[entries[in_step] - start])
                rows.append(in_step)
        flat = ak.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        flat = flat[np.argsort(np.concatenate(rows))]
        return _as_collections(flat, self.collections)


def _as_collections(flat, collections) -> ak.Array:
    """NanoAOD's flat branches (``Jet_pt``) -> one record per object (``Jet.pt``)."""
    out = {name: flat[name] for name in EVENT_ID_BRANCHES}
    for collection in collections:
        prefix = collection + "_"
        fields = [f for f in ak.fields(flat) if f.startswith(prefix)]
        if not fields:
            raise ValueError(f"overlay: the ZeroBias files have no '{collection}' "
                             "collection")
        out[collection] = ak.zip({f[len(prefix):]: flat[f] for f in fields})
    return ak.zip(out, depth_limit=1)


# ── the in-file shuffle ───────────────────────────────────────────


def shuffle_entries(entries: np.ndarray, seed: int, pool_index: int) -> np.ndarray:
    """*entries* reordered by a hash of (seed, pool file, entry).

    A fixed integer hash, not a numpy random stream, so the order depends on
    the seed alone and not on the numpy version.
    """
    salt = _splitmix64(np.array([seed], dtype=np.uint64) ^ np.uint64(pool_index))
    keys = _splitmix64(salt + np.asarray(entries).astype(np.uint64))
    return np.asarray(entries)[np.argsort(keys, kind="stable")]


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """The splitmix64 finalizer, element-wise (uint64 arithmetic wraps)."""
    z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))
