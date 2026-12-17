"""The ZeroBias half of the overlay: pairing plans, picking, DataClean, merging.

The ZeroBias inputs are small ROOT files written here in the NanoAOD layout
(``ncscRechits``, ``cscRechits_X``, ...), so the picker reads them exactly as
it reads the real pool.  Every ZeroBias event carries a unique ``event``
number, which is how the tests see which events were picked.
"""

import json
import math

import awkward as ak
import numpy as np
import pytest
import uproot

from suep_plot import overlay_pool
from suep_plot.histdefs import Selection
from suep_plot.overlay import (CleaningCuts, Overlay, OverlayConfig, ZeroBiasSource,
                               add_zerobias, clean_mc, clean_zerobias)
from suep_plot.overlay_pool import (PoolPlan, ZeroBiasPicker, build_sample_plan,
                                    load_pool, load_sample_plan, make_plans, plan_dir,
                                    require_plans, shuffle_entries)

CUTS = CleaningCuts(csc_tpeak=(-30, 40), rpc_bx=(0, 1), dr=0.4, genjet_pt=10)
RECHITS = ("cscRechits", "dtRecHits", "rpcRecHits")
# Run 1, lumi sections 1-3 are certified; lumi section 4 is not.
CERTIFIED_LUMIS = {"1": [[1, 3]]}
EVENTS_PER_LUMI = 3
LUMIS_PER_FILE = 4          # 12 events per file, 9 of them certified


def _position(x, y, z):
    r = math.hypot(x, y)
    return {"X": x, "Y": y, "Z": z, "Eta": math.asinh(z / r), "Phi": math.atan2(y, x)}


ENDCAP = _position(200.0, 0.0, 700.0)
BARREL = _position(420.0, 0.0, 100.0)
FAR_BARREL = _position(0.0, 420.0, 100.0)    # 90 degrees in phi from BARREL


def _jagged(values, dtype, counts):
    return ak.unflatten(np.asarray(values, dtype=dtype), counts)


def _hits(position, n_events, extra=None):
    """One rechit per event at *position*, with *extra* fields."""
    columns = {f: _jagged([v] * n_events, np.float32, [1] * n_events)
               for f, v in position.items()}
    for field, (value, dtype) in (extra or {}).items():
        columns[field] = _jagged([value] * n_events, dtype, [1] * n_events)
    return ak.zip(columns)


def _write_zerobias_file(path, first_event_number):
    """A ZeroBias file: run 1, LUMIS_PER_FILE lumi sections, one rechit per
    system per event, and one jet and one muon pointing at the DT/RPC hit."""
    n = EVENTS_PER_LUMI * LUMIS_PER_FILE
    jet = ak.zip({"pt": _jagged([50.0] * n, np.float32, [1] * n),
                  "eta": _jagged([BARREL["Eta"]] * n, np.float32, [1] * n),
                  "phi": _jagged([BARREL["Phi"]] * n, np.float32, [1] * n)})
    muon = ak.zip({"pt": _jagged([50.0] * n, np.float32, [1] * n),
                   "eta": _jagged([ENDCAP["Eta"]] * n, np.float32, [1] * n),
                   "phi": _jagged([ENDCAP["Phi"]] * n, np.float32, [1] * n),
                   "charge": _jagged([1] * n, np.int32, [1] * n)})
    data = {
        "run": np.ones(n, dtype=np.uint32),
        "luminosityBlock": np.repeat(np.arange(1, LUMIS_PER_FILE + 1),
                                     EVENTS_PER_LUMI).astype(np.uint32),
        "event": np.arange(first_event_number, first_event_number + n, dtype=np.uint64),
        # A noise flag that fails every third event (entries 2, 5, 8, 11).
        "Flag_good": np.arange(n) % 3 != 2,
        "cscRechits": _hits(ENDCAP, n, {"Tpeak": (0.0, np.float32)}),
        "dtRecHits": _hits(FAR_BARREL, n),
        "rpcRecHits": _hits(BARREL, n, {"Bx": (0, np.int32)}),
        "Jet": jet,
        "Muon": muon,
    }
    with uproot.recreate(path) as root_file:
        root_file.mktree("Events", {k: v.type if isinstance(v, ak.Array) else v.dtype
                                    for k, v in data.items()},
                         field_name=lambda outer, inner: f"{outer}_{inner}",
                         counter_name=lambda counted: "n" + counted)
        root_file["Events"].extend(data)


@pytest.fixture(autouse=True)
def count_in_this_process(monkeypatch):
    """The stand-in counters below are lambdas, which a spawned process could
    neither receive nor see monkeypatched: count in the test's process."""
    monkeypatch.setattr(overlay_pool, "COUNT_IN_PROCESSES", False)


@pytest.fixture
def zerobias_files(tmp_path):
    """Six ZeroBias files (events numbered 1000 per file) and the lumi mask."""
    paths = []
    for i in range(6):
        path = tmp_path / f"zb_{i}.root"
        _write_zerobias_file(str(path), first_event_number=1000 * i)
        paths.append(str(path))
    mask = tmp_path / "golden.json"
    mask.write_text(json.dumps(CERTIFIED_LUMIS))
    return paths, str(mask)


def _pool(files, mask, seed=12345, certified=None):
    if certified is None:
        certified = [EVENTS_PER_LUMI * 3] * len(files)   # 9 per test file
    return PoolPlan("zb_test", mask, "", seed, tuple(files), tuple(certified))


def _picker(pool, plans, collections=RECHITS):
    return ZeroBiasPicker.in_memory(pool, plans, collections)


def _event_numbers(partners):
    return [int(e) for e in partners.event]


# ── the plan ──────────────────────────────────────────────────────


def test_each_mc_file_gets_its_own_range_of_events():
    pool = _pool([f"zb_{i}" for i in range(10)], "mask.json")        # 90 events
    plan = build_sample_plan("qcd", ["a.root", "b.root", "c.root"], [20, 30, 25], pool)

    assert plan.lengths == (20, 30, 25)
    assert plan.starts == (0, 20, 50)                 # consecutive, disjoint
    assert plan.range_of("b.root") == (20, 30)
    assert sorted(plan.order) == list(range(10))      # every pool file, once


def test_the_order_depends_on_the_run_seed_and_the_sample():
    pool = _pool([f"zb_{i}" for i in range(50)], "mask.json")
    files, entries = ["a.root", "b.root"], [5, 5]

    same = build_sample_plan("qcd", files, entries, pool)
    assert build_sample_plan("qcd", files, entries, pool) == same
    assert build_sample_plan("wlnu", files, entries, pool).order != same.order
    other_run = _pool(pool.files, "mask.json", seed=pool.seed + 1)
    assert build_sample_plan("qcd", files, entries, other_run).order != same.order


def test_a_sample_larger_than_the_pool_shares_it_in_proportion(capsys):
    pool = _pool([f"zb_{i}" for i in range(10)], "mask.json")        # 90 events
    plan = build_sample_plan("qcd", ["a.root", "b.root"], [60, 120], pool)

    assert plan.lengths == (30, 60) and plan.starts == (0, 30)
    assert "reused partner" in capsys.readouterr().out


def test_a_pool_without_certified_events_is_refused():
    pool = _pool(["zb_0", "zb_1"], "m", certified=[0, 0])
    with pytest.raises(SystemExit, match="no event the lumi mask certifies"):
        build_sample_plan("qcd", ["a.root"], [5], pool)


@pytest.fixture
def fake_pool_listing(monkeypatch, zerobias_files):
    """make_plans with the pool listed from the test files, every MC file
    holding 20 entries, and a clock that ticks."""
    files, mask = zerobias_files
    monkeypatch.setattr(overlay_pool, "pool_definition", lambda name: {"files": files})
    monkeypatch.setattr("suep_plot.inputs.resolve_sample_files",
                        lambda cfg: list(cfg["files"]))
    monkeypatch.setattr(overlay_pool, "count_entries", lambda path: 20)
    ticks = iter(range(1_000_000, 2_000_000, 1000))
    monkeypatch.setattr(overlay_pool.time, "time_ns", lambda: next(ticks))
    return files, mask


def _make(run, mask, sample_files, cache):
    make_plans(run, "zb_test", mask, sample_files, workers=2, cache_dir=cache)


def test_plans_count_the_events_and_are_then_frozen(tmp_path, fake_pool_listing):
    files, mask = fake_pool_listing
    run, cache = tmp_path / "run", tmp_path / "cache"

    _make(run, mask, {"qcd": ["a.root", "b.root"]}, cache)
    first_pool = load_pool(plan_dir(run))
    first_plan = load_sample_plan(plan_dir(run), "qcd")
    _make(run, mask, {"qcd": ["a.root", "b.root", "c.root"]}, cache)

    assert load_pool(plan_dir(run)) == first_pool
    assert load_sample_plan(plan_dir(run), "qcd") == first_plan
    assert first_pool.files == tuple(files)
    assert first_pool.certified == (9,) * len(files)          # counted from the files
    assert first_plan.entries == (20, 20) and first_plan.lengths == (20, 20)


def test_a_new_run_directory_gets_a_new_seed(tmp_path, fake_pool_listing):
    _, mask = fake_pool_listing
    _make(tmp_path / "run_a", mask, {"qcd": ["a.root"]}, tmp_path / "cache")
    _make(tmp_path / "run_b", mask, {"qcd": ["a.root"]}, tmp_path / "cache")

    assert (load_pool(plan_dir(tmp_path / "run_a")).seed
            != load_pool(plan_dir(tmp_path / "run_b")).seed)


def test_the_counts_are_cached_across_run_directories(tmp_path, fake_pool_listing,
                                                       monkeypatch):
    files, mask = fake_pool_listing
    opened = []
    monkeypatch.setattr(overlay_pool, "count_entries",
                        lambda path: opened.append(path) or 20)

    _make(tmp_path / "run_a", mask, {"qcd": ["a.root", "b.root"]}, tmp_path / "cache")
    _make(tmp_path / "run_b", mask, {"qcd": ["a.root", "b.root"]}, tmp_path / "cache")
    monkeypatch.setattr(overlay_pool, "certified_entries",
                        lambda path, mask: pytest.fail("pool file reopened"))
    _make(tmp_path / "run_c", mask, {"qcd": ["a.root"]}, tmp_path / "cache")

    assert opened == ["a.root", "b.root"]


def test_an_unreadable_mc_file_is_fatal(tmp_path, fake_pool_listing, monkeypatch):
    _, mask = fake_pool_listing

    def count(path):
        raise OSError("gone")
    monkeypatch.setattr(overlay_pool, "count_entries", count)
    with pytest.raises(SystemExit, match="could not be read"):
        _make(tmp_path / "run", mask, {"qcd": ["a.root"]}, tmp_path / "cache")


def test_an_unreadable_pool_file_counts_as_empty(tmp_path, fake_pool_listing,
                                                 monkeypatch, capsys):
    files, mask = fake_pool_listing
    real = overlay_pool.certified_entries

    def flaky(path, lumi_mask, event_filters=()):
        if path == files[2]:
            raise OSError("gone")
        return real(path, lumi_mask, event_filters)
    monkeypatch.setattr(overlay_pool, "certified_entries", flaky)

    _make(tmp_path / "run", mask, {"qcd": ["a.root"]}, tmp_path / "cache")

    assert load_pool(plan_dir(tmp_path / "run")).certified[2] == 0
    assert "could not be read" in capsys.readouterr().out


def test_the_counting_processes_count_like_this_one(zerobias_files, monkeypatch):
    files, mask = zerobias_files
    monkeypatch.setattr(overlay_pool, "COUNT_IN_PROCESSES", True)
    monkeypatch.setattr(overlay_pool, "COUNT_BATCH", 2)
    broken = files[0] + ".missing"

    entries, failed = overlay_pool._count_all([*files, broken], overlay_pool.count_entries, 2)
    certified, _ = overlay_pool._count_all(files, overlay_pool._CertifiedCounter(mask), 2)

    assert entries == {path: 12 for path in files} and failed == [broken]
    assert certified == {path: 9 for path in files}


def test_event_filters_drop_zerobias_events_from_the_pool(zerobias_files):
    from coffea.lumi_tools import LumiMask
    files, mask = zerobias_files
    lumi = LumiMask(mask)

    assert list(overlay_pool.certified_entries(files[0], lumi)) == list(range(9))
    kept = overlay_pool.certified_entries(files[0], lumi, ("Flag_good",))
    assert list(kept) == [0, 1, 3, 4, 6, 7]                 # certified and flagged
    counted, _ = overlay_pool._count_all(
        files, overlay_pool._CertifiedCounter(mask, ("Flag_good",)), 2)
    assert counted == {path: 6 for path in files}
    with pytest.raises(ValueError, match="Flag_missing"):
        overlay_pool.certified_entries(files[0], lumi, ("Flag_missing",))


def test_only_filtered_zerobias_events_are_partners(zerobias_files):
    files, mask = zerobias_files
    pool = PoolPlan("zb_test", mask, "", 12345, tuple(files), (6,) * len(files),
                    ("Flag_good",))
    plan = build_sample_plan("qcd", ["mc_a.root"], [30], pool)
    partners, reused = _picker(pool, {"qcd": plan}).pick("qcd", "mc_a.root", 0, 30)
    numbers = _event_numbers(partners)
    assert len(set(numbers)) == 30 and not reused.any()
    assert all(n % 1000 % 3 != 2 for n in numbers)           # never a failing entry


def test_a_plan_made_with_other_event_filters_is_refused(tmp_path, fake_pool_listing):
    _, mask = fake_pool_listing
    _make(tmp_path / "run", mask, {"qcd": ["a.root"]}, tmp_path / "cache")
    with pytest.raises(SystemExit, match="event filters"):
        require_plans(tmp_path / "run", "zb_test", mask, {"qcd": ["a.root"]},
                      ("Flag_good",))


def test_a_plan_made_for_another_pool_is_refused(tmp_path, fake_pool_listing):
    _, mask = fake_pool_listing
    _make(tmp_path / "run", mask, {"qcd": ["a.root"]}, tmp_path / "cache")
    with pytest.raises(SystemExit, match="new output directory"):
        make_plans(tmp_path / "run", "other_pool", mask, {"qcd": ["a.root"]},
                   cache_dir=tmp_path / "cache")


def test_processing_without_plans_is_refused(tmp_path, zerobias_files):
    _, mask = zerobias_files
    with pytest.raises(SystemExit, match="overlay-plan"):
        require_plans(tmp_path / "run", "zb_test", mask, {"qcd": ["a.root"]})


def test_a_file_missing_from_the_plan_is_refused(tmp_path, fake_pool_listing):
    _, mask = fake_pool_listing
    _make(tmp_path / "run", mask, {"qcd": ["a.root"]}, tmp_path / "cache")

    require_plans(tmp_path / "run", "zb_test", mask, {"qcd": ["a.root"]})
    with pytest.raises(SystemExit, match="not in the frozen pairing plan"):
        require_plans(tmp_path / "run", "zb_test", mask, {"qcd": ["a.root", "new.root"]})


def test_plans_of_the_old_file_block_scheme_are_refused(tmp_path):
    directory = plan_dir(tmp_path / "run")
    directory.mkdir(parents=True)
    (directory / "pool.json").write_text(json.dumps(
        {"name": "zb_test", "lumi_mask": "m", "lumi_mask_sha256": "", "seed": 1,
         "files": ["zb_0"]}))
    with pytest.raises(SystemExit, match="older version"):
        load_pool(directory)


# ── the in-file shuffle ───────────────────────────────────────────


def test_the_in_file_shuffle_is_a_seeded_permutation():
    entries = np.arange(0, 200, 2)
    shuffled = shuffle_entries(entries, seed=7, pool_index=3)

    assert sorted(shuffled.tolist()) == entries.tolist()
    assert shuffled.tolist() != entries.tolist()
    assert np.array_equal(shuffle_entries(entries, seed=7, pool_index=3), shuffled)
    assert not np.array_equal(shuffle_entries(entries, seed=8, pool_index=3), shuffled)
    assert not np.array_equal(shuffle_entries(entries, seed=7, pool_index=4), shuffled)


# ── picking ───────────────────────────────────────────────────────


@pytest.fixture
def two_file_sample(zerobias_files):
    """Sample 'qcd' with two MC files of 27 entries: each owns 27 of the
    pool's 54 certified events, i.e. three ZeroBias files' worth."""
    files, mask = zerobias_files
    pool = _pool(files, mask)
    plan = build_sample_plan("qcd", ["mc_a.root", "mc_b.root"], [27, 27], pool)
    return _picker(pool, {"qcd": plan}), pool


def test_partners_are_certified_and_never_repeated_within_a_file(two_file_sample):
    picker, _ = two_file_sample
    partners, reused = picker.pick("qcd", "mc_a.root", 0, 27)

    numbers = _event_numbers(partners)
    assert len(set(numbers)) == 27 and not reused.any()
    assert all(int(lumi) <= 3 for lumi in partners.luminosityBlock)   # certified


def test_filtered_entries_get_the_partners_they_have_unfiltered(two_file_sample):
    """A prefilter drops events before the overlay: the kept ones keep their
    partners, because a partner follows from the MC entry number."""
    picker, _ = two_file_sample
    whole, _ = picker.pick("qcd", "mc_a.root", 0, 27)
    kept = np.array([2, 5, 6, 20])
    some, reused = picker.pick("qcd", "mc_a.root", 0, 27, entries=kept)
    assert _event_numbers(some) == [_event_numbers(whole)[i] for i in kept]
    assert len(reused) == 4


def test_no_entries_left_gives_no_partners_with_every_field(two_file_sample):
    picker, _ = two_file_sample
    whole, _ = picker.pick("qcd", "mc_a.root", 0, 3)
    none, reused = picker.pick("qcd", "mc_a.root", 0, 27, entries=np.array([], int))
    assert len(none) == 0 and len(reused) == 0
    assert set(none.fields) == set(whole.fields)


def test_two_mc_files_of_a_sample_share_no_partner(two_file_sample):
    picker, _ = two_file_sample
    a, _ = picker.pick("qcd", "mc_a.root", 0, 27)
    b, _ = picker.pick("qcd", "mc_b.root", 0, 27)
    assert not set(_event_numbers(a)) & set(_event_numbers(b))


def test_a_zerobias_file_split_between_two_mc_files_gives_each_other_events(
        zerobias_files):
    files, mask = zerobias_files
    pool = _pool(files, mask)
    plan = build_sample_plan("qcd", ["mc_a.root", "mc_b.root"], [5, 10], pool)
    picker = _picker(pool, {"qcd": plan})

    a, _ = picker.pick("qcd", "mc_a.root", 0, 5)
    b, _ = picker.pick("qcd", "mc_b.root", 0, 10)

    first_file = _event_numbers(a)[0] // 1000
    shared = [n for n in _event_numbers(b) if n // 1000 == first_file]
    assert len(shared) == 4                    # the rest of mc_a's first file
    assert not set(_event_numbers(a)) & set(_event_numbers(b))


def test_chunking_does_not_change_any_pair(two_file_sample):
    picker, _ = two_file_sample
    whole, _ = picker.pick("qcd", "mc_a.root", 0, 20)
    first, _ = picker.pick("qcd", "mc_a.root", 0, 7)
    rest, _ = picker.pick("qcd", "mc_a.root", 7, 20)
    assert _event_numbers(first) + _event_numbers(rest) == _event_numbers(whole)


def test_events_inside_a_zerobias_file_are_shuffled(two_file_sample):
    picker, _ = two_file_sample
    first_file, _ = picker.pick("qcd", "mc_a.root", 0, 9)   # one file's certified events
    numbers = _event_numbers(first_file)
    assert numbers != sorted(numbers)
    assert len({n // 1000 for n in numbers}) == 1           # all from that one file


def test_a_file_that_outgrows_its_range_reuses_and_says_so(two_file_sample):
    picker, _ = two_file_sample
    partners, reused = picker.pick("qcd", "mc_a.root", 25, 30)

    assert reused.tolist() == [False, False, True, True, True]
    first, _ = picker.pick("qcd", "mc_a.root", 0, 3)
    assert _event_numbers(partners)[2:] == _event_numbers(first)   # wrapped around


def test_a_pool_file_that_changed_since_the_plan_is_refused(zerobias_files):
    files, mask = zerobias_files
    pool = _pool(files, mask, certified=[8] * len(files))     # really 9 each
    plan = build_sample_plan("qcd", ["mc_a.root"], [5], pool)
    with pytest.raises(ValueError, match="changed since the plan was made"):
        _picker(pool, {"qcd": plan}).pick("qcd", "mc_a.root", 0, 5)


def test_the_picker_reloads_its_plans_after_pickling(tmp_path, fake_pool_listing):
    import pickle

    _, mask = fake_pool_listing
    _make(tmp_path / "run", mask, {"qcd": ["mc_a.root"]}, tmp_path / "cache")
    picker = ZeroBiasPicker(plan_dir(tmp_path / "run"), RECHITS)
    expected, _ = picker.pick("qcd", "mc_a.root", 0, 5)

    clone = pickle.loads(pickle.dumps(picker))
    assert clone._pool is None and clone._certified == {}
    assert _event_numbers(clone.pick("qcd", "mc_a.root", 0, 5)[0]) == _event_numbers(expected)


# ── DataClean and the merge ───────────────────────────────────────


SELECTIONS = {
    "jet_sel_foriso": Selection(expression="events.Jet.pt > 20", collection="Jet"),
    "muon_sel_foriso": Selection(expression="events.Muon.pt > 10", collection="Muon"),
}


class _Settings(tuple):
    """Stands in for custom.params.Settings: only _replace is called on it."""

    def _replace(self, **kwargs):
        return self


def _no_derive(events, settings, selections):
    return events


def test_data_clean_drops_hits_near_the_zerobias_jets_and_muons(two_file_sample):
    picker, pool = two_file_sample
    picker = _picker(pool, picker._plans, collections=(*RECHITS, "Jet", "Muon"))
    partners, _ = picker.pick("qcd", "mc_a.root", 0, 4)

    cleaned = clean_zerobias(partners, 0.4, SELECTIONS, _no_derive, _Settings())

    keep = {c: ak.to_list(ak.flatten(cleaned[c].dataCleanKeep)) for c in RECHITS}
    assert keep["rpcRecHits"] == [False] * 4      # on the jet axis
    assert keep["dtRecHits"] == [True] * 4        # far from both
    # the muon (pT 50, nearly straight) points at the CSC hit
    assert keep["cscRechits"] == [False] * 4


def test_data_clean_ignores_objects_its_selections_reject(two_file_sample):
    picker, pool = two_file_sample
    picker = _picker(pool, picker._plans, collections=(*RECHITS, "Jet", "Muon"))
    partners, _ = picker.pick("qcd", "mc_a.root", 0, 4)
    strict = {**SELECTIONS,
              "jet_sel_foriso": Selection(expression="events.Jet.pt > 100",
                                          collection="Jet")}

    cleaned = clean_zerobias(partners, 0.4, strict, _no_derive, _Settings())

    assert ak.to_list(ak.flatten(cleaned.rpcRecHits.dataCleanKeep)) == [True] * 4


def _mc_events(n):
    """n simulated events: one in-time CSC hit on a gen jet, one far DT hit."""
    genjet = ak.zip({"pt": _jagged([50.0] * n, np.float32, [1] * n),
                     "eta": _jagged([ENDCAP["Eta"]] * n, np.float32, [1] * n),
                     "phi": _jagged([ENDCAP["Phi"]] * n, np.float32, [1] * n)})
    gen = ak.zip({f: _jagged([], dtype, [0] * n) for f, dtype in
                  (("pdgId", np.int32), ("status", np.int32), ("pt", np.float32),
                   ("eta", np.float32), ("phi", np.float32))})
    return ak.zip({
        "cscRechits": _hits(ENDCAP, n, {"Tpeak": (0.0, np.float32)}),
        "dtRecHits": _hits(FAR_BARREL, n),
        "rpcRecHits": _hits(BARREL, n, {"Bx": (5, np.int32)}),
        "GenJet": genjet, "GenPart": gen,
    }, depth_limit=1)


def test_the_merge_appends_the_kept_zerobias_hits_after_the_simulated_ones(two_file_sample):
    picker, _ = two_file_sample
    events = clean_mc(_mc_events(3), CUTS)
    partners, _ = picker.pick("qcd", "mc_a.root", 0, 3)

    merged = add_zerobias(events, partners)

    # CSC: the simulated hit is kept (in time, on the gen jet), then the ZeroBias one
    assert ak.to_list(merged.cscRechits.fromZeroBias) == [[False, True]] * 3
    # DT: the simulated hit is far from everything, so only ZeroBias remains
    assert ak.to_list(merged.dtRecHits.fromZeroBias) == [[True]] * 3
    assert ak.num(merged.cscRechitsZB).tolist() == [1, 1, 1]


def test_a_rechit_field_on_one_side_only_is_refused(two_file_sample):
    picker, _ = two_file_sample
    events = clean_mc(_mc_events(2), CUTS)
    partners, _ = picker.pick("qcd", "mc_a.root", 0, 2)
    partners["dtRecHits"] = ak.with_field(partners.dtRecHits, 1, "llpIdx")

    with pytest.raises(ValueError, match="only ZeroBias \\['llpIdx'\\]"):
        add_zerobias(events, partners)


def test_overlay_apply_names_each_partner(two_file_sample):
    picker, _ = two_file_sample
    config = OverlayConfig(CUTS, ZeroBiasSource("zb_test", "m", data_clean_dr=None))
    overlay = Overlay(config, picker)

    events = overlay.apply(_mc_events(4), "qcd", "mc_a.root", 0, 4)
    expected, _ = picker.pick("qcd", "mc_a.root", 0, 4)

    assert ak.to_list(events.overlay.event) == _event_numbers(expected)
    assert ak.to_list(events.overlay.reused) == [False] * 4
    assert ak.to_list(events.cscRechitsZB.dataCleanKeep) == [[True]] * 4
