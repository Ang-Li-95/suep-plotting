"""histograms.yaml 'prefilter': only events passing it are processed, so
every region applies it on top of its own cuts; sumw and the event count
still cover every event read."""
import awkward as ak
import numpy as np
import pytest
import uproot

from suep_plot.config import ConfigError
from suep_plot.histdefs import Axis, Histogram, Selection

SELECTIONS = {
    "trig_a": Selection("events.HLT.A"),
    "trig_b": Selection("events.HLT.B"),
    "has_muon": Selection("ak.num(events.Muon) >= 1"),
    "not_b": Selection("~events.HLT.B"),
}


def _hist(name, selections):
    return Histogram(name, Axis("ak.num(events.Muon)", 5, 0, 5), selections=selections)


def test_a_prefilter_names_known_selections(tmp_path):
    from suep_plot.configset import load_config_set

    (tmp_path / "selections.yaml").write_text("trig_a: events.HLT.A\n")
    (tmp_path / "histograms.yaml").write_text('prefilter: "trig_a & trig_c"\n')
    with pytest.raises(ConfigError, match="trig_c"):
        load_config_set(tmp_path)


def test_a_region_without_a_trigger_sees_only_prefiltered_events(nano_file):
    hists = {"all/n": _hist("all/n", ())}
    full = _run(nano_file, "", hists)
    cut = _run(nano_file, "trig_a", hists)
    # 'all' with prefilter trig_a == a region cutting on trig_a without one.
    only_a = _run(nano_file, "", {"all/n": _hist("all/n", ("trig_a",))})
    np.testing.assert_allclose(cut["histograms"]["all/n"].values(),
                               only_a["histograms"]["all/n"].values())
    assert cut["histograms"]["all/n"].values().sum() < full["histograms"]["all/n"].values().sum()


@pytest.fixture
def nano_file(tmp_path):
    """40 events: HLT_A on every 4th, HLT_B on every 5th, 0-3 muons each."""
    n = 40
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 4, n)
    path = tmp_path / "nano.root"
    with uproot.recreate(path) as f:
        f["Events"] = {
            "run": np.ones(n, np.uint32),
            "luminosityBlock": np.ones(n, np.uint32),
            "event": np.arange(n, dtype=np.uint64),
            "genWeight": rng.normal(1.0, 0.3, n).astype(np.float32),
            "HLT_A": np.arange(n) % 4 == 0,
            "HLT_B": np.arange(n) % 5 == 0,
            "Muon": ak.zip({"pt": ak.unflatten(
                rng.uniform(5, 50, int(counts.sum())).astype(np.float32), counts)}),
        }
    return str(path)


def _run(path, prefilter, hists=None):
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

    from suep_plot.processor import SuepProcessor

    if hists is None:
        hists = {"a/n": _hist("a/n", ("trig_a",)),
                 "b/n": _hist("b/n", ("trig_b", "has_muon"))}
    events = NanoEventsFactory.from_root(
        {path: "Events"}, mode="eager", schemaclass=NanoAODSchema,
        metadata={"dataset": "s"}).events()
    proc = SuepProcessor(hists, SELECTIONS, {}, {"s": {}}, prefilter=prefilter)
    return proc.process(events)


def test_regions_that_require_a_trigger_are_unchanged(nano_file):
    full = _run(nano_file, "")
    cut = _run(nano_file, "trig_a | trig_b")

    for name in full["histograms"]:
        np.testing.assert_allclose(cut["histograms"][name].values(),
                                   full["histograms"][name].values())
    assert cut["sumw"] == pytest.approx(full["sumw"])
    assert cut["nevents"] == full["nevents"] == {"s": 40}

    flow, flow_cut = full["cutflow"]["s"], cut["cutflow"]["s"]
    assert flow_cut["total"]["raw"] == 40
    assert flow_cut["total"]["wtd"] == pytest.approx(flow["total"]["wtd"])
    assert flow_cut["prefilter"]["raw"] == 16          # 10 (A) + 8 (B) - 2 (both)
    assert flow_cut["trig_a"] == pytest.approx(flow["trig_a"])


def test_the_prefilter_is_a_written_out_combination(nano_file):
    hists = {"all/n": _hist("all/n", ())}
    both = _run(nano_file, "(trig_a | trig_b) & ~trig_b", hists)
    only_a_not_b = _run(nano_file, "", {"all/n": _hist("all/n", ("trig_a", "not_b"))})
    np.testing.assert_allclose(both["histograms"]["all/n"].values(),
                               only_a_not_b["histograms"]["all/n"].values())
    assert both["cutflow"]["s"]["prefilter"]["raw"] == 8      # 10 with A, 2 also B


@pytest.mark.parametrize("bad", ["trig_a or trig_b", "trig_a &", "events.HLT.A", "[trig_a]"])
def test_a_prefilter_is_names_and_operators_only(tmp_path, bad):
    from suep_plot.configset import load_config_set

    (tmp_path / "selections.yaml").write_text("trig_a: events.HLT.A\ntrig_b: events.HLT.B\n")
    (tmp_path / "histograms.yaml").write_text(f"prefilter: {bad!r}\n" if bad[0] != "["
                                               else f"prefilter: {bad}\n")
    with pytest.raises(ConfigError, match="prefilter"):
        load_config_set(tmp_path)
