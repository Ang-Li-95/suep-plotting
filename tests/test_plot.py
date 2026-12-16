"""Plot-side helpers: flow folding, xs scaling, merging, cutflow tables."""

import pickle

import hist
import numpy as np
import pytest

from suep_plot.derived import _plot_efficiency
from suep_plot.figures import _fold_flow, prep_1d
from suep_plot.results import apply_xs_scaling, merge_results, write_cutflow


def make_hist(sample, vals, weights=None):
    h = hist.Hist(
        hist.axis.StrCategory([], name="dataset", growth=True),
        hist.axis.Regular(2, 0, 100, name="x"),
        storage=hist.storage.Weight(),
    )
    h.fill(dataset=sample, x=vals, weight=weights)
    return h


def make_hist_2d(sample, xs, ys):
    h = hist.Hist(
        hist.axis.StrCategory([], name="dataset", growth=True),
        hist.axis.Regular(2, 0, 100, name="x"),
        hist.axis.Regular(2, 0, 100, name="y"),
        storage=hist.storage.Weight(),
    )
    h.fill(dataset=sample, x=xs, y=ys)
    return h


def test_fold_flow():
    h = make_hist("s", [-10, 25, 75, 150, 200])
    sh = _fold_flow(h[{"dataset": "s"}])
    assert list(sh.view().value) == [2.0, 3.0]         # under->first, over->last
    assert sh.sum(flow=True).value == sh.sum().value   # flow bins emptied


def test_prep_1d_folds_flow_by_default():
    """Every entry lands on the canvas unless the config opts out."""
    sh = make_hist("s", [-10, 25, 75, 150, 200])[{"dataset": "s"}]
    assert list(prep_1d(sh, {}).view().value) == [2.0, 3.0]
    assert list(prep_1d(sh, {"flow": "sum"}).view().value) == [2.0, 3.0]
    assert list(prep_1d(sh, {"flow": "none"}).view().value) == [1.0, 1.0]


def test_prep_1d_xlim_cuts_the_axis_and_treats_the_rest_as_flow():
    h = hist.Hist(hist.axis.Regular(8, -200, 200, name="x"), storage=hist.storage.Weight())
    h.fill([-300, -150, -60, -10, 10, 40, 49, 120, 250])
    folded = prep_1d(h, {"xlim": [-50, 50]})
    assert list(folded.axes[0].edges) == [-50.0, 0.0, 50.0]
    assert list(folded.view().value) == [4.0, 5.0]            # 3 below, 2 above folded
    dropped = prep_1d(h, {"xlim": [-50, 50], "flow": "none"})
    assert list(dropped.view().value) == [1.0, 3.0]
    # An edge that is a rounding error away from a float bin edge.
    g = hist.Hist(hist.axis.Regular(10, 0, 1, name="x"), storage=hist.storage.Weight())
    assert np.allclose(prep_1d(g, {"xlim": [0.3, 0.7]}).axes[0].edges, [0.3, 0.4, 0.5, 0.6, 0.7])


def test_apply_xs_scaling():
    h = make_hist("mc", [25, 75])
    hists = {"h": h}
    sample_defs = {"mc": {"xs": 2.0}, "data": {"is_data": True}}
    apply_xs_scaling(hists, sample_defs, {"mc": 100.0}, lumi=5.0)
    # factor = 2 * 5 * 1000 / 100 = 100
    assert list(h[{"dataset": "mc"}].view().value) == [100.0, 100.0]


def test_merge_results(tmp_path):
    for s, vals in (("a", [25]), ("b", [75, 75])):
        payload = {"histograms": {"met": make_hist(s, vals)},
                   "samples": {s: {"label": s}},
                   "hist_defs": {"met": {"bins": 2}},
                   "sumw": {s: 1.0}, "nevents": {s: len(vals)},
                   "cutflow": {s: {"total": {"raw": len(vals), "wtd": float(len(vals))}}}}
        with open(tmp_path / f"{s}.pkl", "wb") as f:
            pickle.dump(payload, f)

    merged = merge_results([str(tmp_path / "a.pkl"), str(tmp_path / "b.pkl")])
    h = merged["histograms"]["met"]
    assert set(h.axes["dataset"]) == {"a", "b"}
    assert h.sum(flow=True).value == 3.0
    assert set(merged["cutflow"]) == {"a", "b"}


def test_merge_results_sums_parts(tmp_path):
    """File-split runs produce several pickles for the *same* sample
    (<sample>.part<k>.pkl); everything keyed by sample must sum, not
    overwrite."""
    for k, vals in ((0, [25]), (1, [75, 75])):
        payload = {"histograms": {"met": make_hist("s", vals)},
                   "samples": {"s": {"label": "s"}},
                   "hist_defs": {"met": {"bins": 2}},
                   "sumw": {"s": float(len(vals))},
                   "nevents": {"s": len(vals)},
                   "cutflow": {"s": {"total": {"raw": len(vals), "wtd": float(len(vals))},
                                     f"only_part{k}": {"raw": 1, "wtd": 1.0}}}}
        with open(tmp_path / f"s.part{k}.pkl", "wb") as f:
            pickle.dump(payload, f)

    merged = merge_results([str(tmp_path / "s.part0.pkl"), str(tmp_path / "s.part1.pkl")])
    assert merged["histograms"]["met"].sum(flow=True).value == 3.0
    assert merged["sumw"] == {"s": 3.0}
    assert merged["nevents"] == {"s": 3}
    assert merged["cutflow"]["s"]["total"] == {"raw": 3, "wtd": 3.0}
    # selections present in only one part are kept as-is
    assert merged["cutflow"]["s"]["only_part0"] == {"raw": 1, "wtd": 1.0}
    assert merged["cutflow"]["s"]["only_part1"] == {"raw": 1, "wtd": 1.0}


def test_plot_efficiency_2d(tmp_path):
    """A 2D num/den pair renders one efficiency map per sample."""
    h_den = make_hist_2d("sig", [25, 25, 75, 75], [25, 75, 25, 75])
    h_num = make_hist_2d("sig", [25, 75], [25, 75])
    cfg = {"type": "efficiency", "numerator": "num", "denominator": "den",
           "label_z": "eff"}
    n = _plot_efficiency("eff_map", cfg, {"num": h_num, "den": h_den},
                         {"sig": {"label": "sig"}}, str(tmp_path),
                         formats=("png",))
    assert n == 1
    assert (tmp_path / "eff_map.png").exists()


def test_write_cutflow(tmp_path):
    cutflow = {"sig": {"total": {"raw": 100, "wtd": 99.5},
                       "baseline": {"raw": 40, "wtd": 39.0}}}
    write_cutflow(cutflow, str(tmp_path))
    txt = (tmp_path / "cutflow.txt").read_text()
    assert "baseline" in txt and "sig" in txt
    csv = (tmp_path / "cutflow.csv").read_text().strip().splitlines()
    assert csv[0] == "sample,selection,raw,weighted"
    assert csv[2].startswith("sig,baseline,40,")


# ── suep-status: completion check and targeted resubmission ──────


def _fake_run(tmp_path, tasks, written):
    """A run directory as suep-submit leaves it, with *written* pickles present."""
    slurm = tmp_path / "slurm"
    (slurm / "filelists").mkdir(parents=True)
    lines = []
    for sample, part in tasks:
        fl = slurm / "filelists" / f"{sample}{'.part' + str(part) if part != '' else ''}.txt"
        fl.write_text("/some/file.root\n")
        lines.append(f"{sample}\t{fl}\t{part}")
    (slurm / "task_list.txt").write_text("\n".join(lines) + "\n")
    (slurm / "job.sh").write_text("#!/bin/bash\nconda activate mds\n")
    for name in written:
        with open(tmp_path / name, "wb") as f:
            pickle.dump({"histograms": {}}, f)
    return tmp_path


def test_status_reports_missing_tasks(tmp_path):
    from suep_plot.status import check

    out = _fake_run(tmp_path, [("sig", 0), ("sig", 1), ("bkg", "")],
                    written=["sig.part0.pkl", "bkg.pkl"])
    done, missing, corrupt = check(str(out))
    assert [t.pkl_name for t in done] == ["sig.part0.pkl", "bkg.pkl"]
    assert [t.index for t in missing] == [1]          # array index, not sample index
    assert corrupt == []


def test_status_flags_truncated_pickle(tmp_path):
    """A task killed mid-write leaves a file that exists but cannot be read."""
    from suep_plot.status import check

    out = _fake_run(tmp_path, [("sig", 0)], written=["sig.part0.pkl"])
    data = (out / "sig.part0.pkl").read_bytes()
    (out / "sig.part0.pkl").write_bytes(data[: len(data) // 2])

    assert [t.index for t in check(str(out))[2]] == [0]      # corrupt
    assert check(str(out), verify=False)[0]                  # existence-only: "done"


def test_status_array_ranges_are_contiguous():
    from suep_plot.status import _format_ranges

    assert _format_ranges([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"
    assert _format_ranges([3]) == "3"
    assert _format_ranges([]) == ""


def _age(path, seconds):
    import os
    import time

    t = time.time() - seconds
    os.utime(path, (t, t))


def test_status_does_not_count_a_pickle_from_an_earlier_submission(tmp_path):
    """Same name, but written before this run was submitted: not this run's output."""
    from suep_plot.status import check, classify

    out = _fake_run(tmp_path, [("sig", 0)], written=["sig.part0.pkl"])
    _age(out / "sig.part0.pkl", 3600)

    by_state, _ = classify(str(out))
    assert [t.index for t in by_state["stale"]] == [0]
    assert [t.index for t in check(str(out))[1]] == [0]      # to redo


def test_a_resubmit_of_a_hand_submitted_run_keeps_its_finished_pickles(tmp_path):
    """jobs.tsv first appears at the resubmit; that is not when the run started."""
    from suep_plot.status import classify, record_submission

    out = _fake_run(tmp_path, [("sig", 0), ("sig", 1)], written=["sig.part0.pkl"])
    _age(out / "slurm" / "task_list.txt", 3600)
    _age(out / "sig.part0.pkl", 1800)

    record_submission(out / "slurm", "123", "1")

    by_state, _ = classify(str(out))
    assert by_state["stale"] == []
    assert [t.index for t in by_state["done"]] == [0]


def test_status_lists_pickles_that_no_task_writes(tmp_path):
    from suep_plot.status import classify

    out = _fake_run(tmp_path, [("sig", "")], written=["sig.pkl", "other.pkl"])

    _, extra = classify(str(out))
    assert [p.name for p in extra] == ["other.pkl"]


def test_sacct_states_are_read_per_array_index():
    from suep_plot.status import parse_sacct

    text = ("100_0|COMPLETED|0:0|00:01:00\n"
            "100_1|FAILED|1:0|00:00:10\n"
            "101_1|RUNNING|0:0|00:00:05\n"          # the resubmission of index 1
            "100_[3-4]|PENDING|0:0|00:00:00\n"      # condensed range: not per index
            "100_5|CANCELLED by 1234|0:0|00:00:00\n")
    states = parse_sacct(text, ["100", "101"])

    assert states[0] == ("COMPLETED", "100")
    assert states[1] == ("RUNNING", "101")       # the latest submission wins
    assert states[5][0] == "CANCELLED"
    assert 3 not in states


def test_resubmit_refuses_a_job_script_that_calls_cli_worker(tmp_path):
    from suep_plot.status import resubmit

    out = _fake_run(tmp_path, [("sig", "")], written=[])
    (out / "slurm" / "job.sh").write_text(
        '#!/bin/bash\npython -m suep_plot.cli_worker --config-dir "/x"\n')

    with pytest.raises(SystemExit, match="cli_worker"):
        resubmit(str(out), dry_run=True)


def test_resubmit_puts_resource_overrides_on_the_sbatch_line(tmp_path, capsys):
    from suep_plot.status import resubmit

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    out = _fake_run(tmp_path / "run", [("sig", "")], written=[])
    (out / "slurm" / "job.sh").write_text(
        f'#!/bin/bash\npython -m suep_plot.cli run --config-dir "{cfg}"\n')

    unhandled = resubmit(str(out), dry_run=True,
                         overrides={"time": "20:00:00", "mem": "16000"})

    line = capsys.readouterr().out
    assert "--time=20:00:00" in line and "--qos=medium" in line
    assert "--mem=16000" in line
    assert unhandled == 1                     # dry run: nothing was submitted


# ── which pickles suep-plot merges ───────────────────────────────


def test_plot_merges_only_the_pickles_of_this_run(tmp_path, capsys):
    from pathlib import Path

    from suep_plot.results import resolve_inputs

    out = _fake_run(tmp_path, [("sig", 0), ("sig", 1)],
                    written=["sig.part0.pkl", "leftover.pkl"])

    files = resolve_inputs(str(out))

    assert [Path(f).name for f in files] == ["sig.part0.pkl"]
    printed = capsys.readouterr().out
    assert "undercounted" in printed and "leftover.pkl" in printed


def test_plot_refuses_a_whole_sample_next_to_its_parts(tmp_path):
    from suep_plot.results import resolve_inputs

    for name in ("sig.pkl", "sig.part0.pkl"):
        with open(tmp_path / name, "wb") as f:
            pickle.dump({"histograms": {}}, f)

    with pytest.raises(SystemExit, match="double counting"):
        resolve_inputs(str(tmp_path))


def test_plot_reports_an_input_that_does_not_exist(tmp_path):
    from suep_plot.results import resolve_inputs

    with pytest.raises(SystemExit, match="input not found"):
        resolve_inputs(str(tmp_path / "nope"))


def test_a_pickle_given_twice_is_merged_once(tmp_path):
    from suep_plot.results import resolve_inputs

    p = tmp_path / "sig.pkl"
    with open(p, "wb") as f:
        pickle.dump({"histograms": {}}, f)

    assert resolve_inputs([str(p), str(tmp_path)]) == [str(p)]


def test_a_truncated_pickle_is_reported_by_name(tmp_path):
    from suep_plot.results import load_results

    p = tmp_path / "sig.pkl"
    p.write_bytes(pickle.dumps({"histograms": {"a": 1}})[:5])

    with pytest.raises(SystemExit, match="sig.pkl"):
        load_results(str(p))


def test_merge_takes_per_object_from_whichever_pickle_filled_it(tmp_path):
    a = {"histograms": {}, "samples": {}, "hist_defs": {"h": {"expression": "x"}}}
    b = {"histograms": {}, "samples": {},
         "hist_defs": {"h": {"expression": "x", "per_object": True}}}
    paths = []
    for name, data in (("a.pkl", a), ("b.pkl", b)):
        with open(tmp_path / name, "wb") as f:
            pickle.dump(data, f)
        paths.append(str(tmp_path / name))

    assert merge_results(paths)["hist_defs"]["h"]["per_object"] is True


# ── region-aware derived plots, folders, gallery ──────────────────


def test_a_region_derived_plot_expands_per_variable():
    from suep_plot.derived import expand_region_derived

    defs = expand_region_derived({
        "matchfrac": {"type": "efficiency", "region": "csc", "numerator": "matched",
                      "denominator": "all", "vars": ["size", "eta"],
                      "label_y": "matched fraction"},
        "prof": {"type": "profile_x", "region": "llp", "cut": "in_csc",
                 "vars": [["eta", "nhits"]]},
        "explicit": {"type": "ratio", "numerator": "a", "denominator": "b"},
    })

    assert defs["csc/matchfrac/size"] == {
        "type": "efficiency", "numerator": "csc/matched/size",
        "denominator": "csc/all/size", "label_y": "matched fraction"}
    assert defs["csc/matchfrac/eta"]["numerator"] == "csc/matched/eta"
    assert defs["llp/prof/eta_vs_nhits"]["source"] == "llp/in_csc/eta_vs_nhits"
    assert defs["explicit"] == {"type": "ratio", "numerator": "a", "denominator": "b"}


def test_figures_of_region_histograms_go_into_folders(tmp_path):
    from suep_plot.figures import plot_histogram

    h = make_hist("sig", [10.0, 60.0])
    plot_histogram(h, {"label": "x", "annotation": "CSC · iso"}, {}, str(tmp_path),
                   "csc/iso/size", formats=("png",))

    assert (tmp_path / "csc" / "iso" / "size.png").exists()


def test_the_gallery_groups_by_folder_and_skips_old_figures(tmp_path):
    import os
    import time

    from suep_plot.gallery import write_gallery

    (tmp_path / "csc" / "all").mkdir(parents=True)
    (tmp_path / "csc" / "all" / "size.png").write_bytes(b"png")
    old = tmp_path / "gone.png"
    old.write_bytes(b"png")
    t = time.time() - 3600
    os.utime(old, (t, t))
    stale_pdf = tmp_path / "csc" / "all" / "size.pdf"
    stale_pdf.write_bytes(b"pdf")
    os.utime(stale_pdf, (t, t))

    page = (tmp_path / "index.html")
    write_gallery(str(tmp_path), formats=("png",), since=time.time() - 60)
    text = page.read_text()

    assert "csc/all/size.png" in text
    assert "gone.png" not in text                    # not written by this run
    assert 'href="csc/all/size.pdf"' not in text     # stale PDF not linked
    assert 'id="filter"' in text


def test_the_root_export_nests_region_histograms(tmp_path):
    import uproot

    from suep_plot.results import export_root

    export_root({"csc/all/size": make_hist("sig", [10.0])}, str(tmp_path / "out.root"))

    with uproot.open(tmp_path / "out.root") as f:
        assert f["csc/all/size/sig"].values().sum() == 1


def test_the_comparison_scripts_load_exactly_the_named_sample(tmp_path):
    """zerobias_2024C must not also pick up zerobias_2024C_ctrl's pickles."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_style

    for name in ("zerobias_2024C.pkl", "zerobias_2024C_ctrl.pkl"):
        with open(tmp_path / name, "wb") as f:
            pickle.dump({"histograms": {}, "samples": {name[:-4]: {}}}, f)

    assert compare_style.samples_in(str(tmp_path)) == ["zerobias_2024C",
                                                       "zerobias_2024C_ctrl"]
    data = compare_style.load_sample(str(tmp_path), "zerobias_2024C")
    assert list(data["samples"]) == ["zerobias_2024C"]


def test_the_comparison_scripts_style_wrappers_reach_suep_plot(tmp_path):
    """cms_label / write_gallery wrap the suep_plot functions of the same name."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_style

    fig, ax, _ = compare_style.figure()
    compare_style.cms_label(ax)
    compare_style.save(fig, str(tmp_path), "one")
    index = compare_style.write_gallery(str(tmp_path), "title", "subtitle",
                                        [("one", 0.5)], "score")
    assert Path(index).exists()


def test_normalize_draws_data_at_unit_area_too(tmp_path, monkeypatch):
    """Data used to stay at raw counts next to unit-area MC."""
    from suep_plot import figures

    h = make_hist("bkg", [10.0] * 30 + [60.0] * 10)
    h += make_hist("data", [10.0] * 3 + [60.0] * 5)
    sample_defs = {"data": {"is_data": True}, "bkg": {"group": "background"}}
    seen = {}

    def ratio_panel(rax, data_hists, bkg_hists):
        seen["ratio"] = [sum(x.sum().value for x in hs)
                         for hs in (data_hists, bkg_hists)]

    def finish(fig, ax, *args, **kwargs):
        seen["top"] = ax.get_ylim()[1]

    monkeypatch.setattr(figures, "_draw_ratio_panel", ratio_panel)
    monkeypatch.setattr(figures, "_finish", finish)
    figures.plot_histogram(h, {"label": "x"}, sample_defs, str(tmp_path), "x",
                           normalize=True, formats=("png",))

    assert seen["ratio"] == pytest.approx([1.0, 1.0])
    assert seen["top"] < 2.0           # unit-area points, not the raw counts


def test_the_event_display_takes_a_system_without_rechits():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import event_display

    hits = {"label": np.array([], dtype=int)}
    assert event_display.cluster_summary(hits, {"match_min_hits": 10}) == []


def test_resubmit_stops_when_slurm_cannot_be_asked(tmp_path, monkeypatch):
    """A failed sacct is not "nothing is pending": those tasks would run twice."""
    import subprocess

    from suep_plot import status

    out = _fake_run(tmp_path, [("sig", 0), ("sig", 1)], written=[])
    status.record_submission(out / "slurm", "777", "0-1")
    monkeypatch.setattr(status.shutil, "which", lambda name: f"/usr/bin/{name}")

    def sacct_fails(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "slurmdbd: connection refused")

    monkeypatch.setattr(status.subprocess, "run", sacct_fails)
    with pytest.raises(SystemExit, match="Nothing was resubmitted"):
        status.resubmit(str(out), dry_run=True)
    # The report alone still works, from the pickles.
    assert status.slurm_states(out / "slurm") == {}

    def sacct_hangs(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 120)

    monkeypatch.setattr(status.subprocess, "run", sacct_hangs)
    with pytest.raises(SystemExit, match="did not answer"):
        status.resubmit(str(out), dry_run=True)


def test_the_comparison_checks_binning_across_signal_and_background():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_sig_bkg

    def one(lo, hi):
        return hist.Hist(hist.axis.Regular(2, lo, hi, name="x"))

    assert compare_sig_bkg.same_edges(one(0, 100), one(0, 100))
    assert not compare_sig_bkg.same_edges(one(0, 100), one(0, 200))
    assert not compare_sig_bkg.same_edges(
        one(0, 100), hist.Hist(hist.axis.Regular(4, 0, 100, name="x")))


def _import_compare_sig_bkg():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_sig_bkg
    return compare_sig_bkg


def test_the_comparison_pairs_each_system_with_every_background_cut():
    """'<SYS>_src' pairs csc_src with the csc cuts and dt_src with the dt ones."""
    csb = _import_compare_sig_bkg()

    class Args:
        sig_cut = "<SYS>_src"
        bkg_cut = ["<SYS>_in_jet", "<SYS>_iso"]

    keys = ["all/csc_src/csc_cluster_size", "trig_dt/dt_src/dt_cluster_size",
            "all/puppi_met", "all/csc_other/csc_cluster_size"]
    assert csb._pairs(keys, Args) == [
        ("all/csc_src/csc_cluster_size",
         {"<SYS>_in_jet": "all/csc_in_jet/csc_cluster_size",
          "<SYS>_iso": "all/csc_iso/csc_cluster_size"},
         "all/csc_cluster_size"),
        ("trig_dt/dt_src/dt_cluster_size",
         {"<SYS>_in_jet": "trig_dt/dt_in_jet/dt_cluster_size",
          "<SYS>_iso": "trig_dt/dt_iso/dt_cluster_size"},
         "trig_dt/dt_cluster_size"),
    ]
    assert csb.cut_label("<SYS>_on_muon") == "on muon"

    class WithData(Args):
        data = ["zerobias_run"]
        data_cut = "<SYS>_src"

    (_, bkg, _), _ = csb._pairs(keys, WithData)
    # the data run's histogram under its own cut, next to the MC cuts
    assert bkg["<SYS>_src"] == "all/csc_src/csc_cluster_size"


def test_the_summed_background_weights_each_sample_by_xs_over_sumw():
    csb = _import_compare_sig_bkg()

    h = hist.Hist(hist.axis.StrCategory(["a", "b"], name="dataset"),
                  hist.axis.Regular(2, 0, 2, name="x"), storage=hist.storage.Weight())
    h.fill(dataset="a", x=[0.5] * 10)          # a: 10 entries in bin 0
    h.fill(dataset="b", x=[1.5] * 10)          # b: 10 entries in bin 1
    bkg_all = {s: {"histograms": {"k": h}, "sumw": {s: 10.0}} for s in "ab"}
    defs = {"a": {"xs": 3.0}, "b": {"xs": 1.0}}

    out = csb.summed_background(bkg_all, ["a", "b"], "k", {}, defs)
    assert out.values() == pytest.approx([0.75, 0.25])

    with pytest.raises(SystemExit, match="no xs"):
        csb.summed_background(bkg_all, ["a", "b"], "k", {}, {"a": {"xs": 3.0}, "b": {}})


def test_the_comparison_lists_the_signals_in_samples_yaml_order(tmp_path):
    """Not by name: clusters_llp_temp2 would sort after every clusters_llp_m..."""
    csb = _import_compare_sig_bkg()

    (tmp_path / "registry.yaml").write_text("other: {files: x.root}\n")
    (tmp_path / "samples.yaml").write_text(
        "_registry: registry.yaml\n"
        "clusters_llp: {label: a}\n"
        "clusters_llp_temp2: {label: b}\n"
        "clusters_llp_mmed1000: {label: c}\n")
    order = csb.config_order([str(tmp_path)])
    assert order == ["clusters_llp", "clusters_llp_temp2", "clusters_llp_mmed1000"]
    names = ["clusters_llp", "clusters_llp_mmed1000", "extra", "clusters_llp_temp2"]
    # a sample the config does not list keeps its place after the listed ones
    assert csb.in_config_order(names, order) == [
        "clusters_llp", "clusters_llp_temp2", "clusters_llp_mmed1000", "extra"]
    assert csb.in_config_order(names, []) == names


@pytest.mark.parametrize("n_sig, ncol", [(6, 1), (12, 2)])
def test_a_long_comparison_legend_takes_two_columns(tmp_path, monkeypatch, n_sig, ncol):
    csb = _import_compare_sig_bkg()
    import matplotlib.pyplot as plt

    def one(seed):
        h = hist.Hist(hist.axis.Regular(10, 0, 10, name="x"), storage=hist.storage.Weight())
        h.fill(x=np.random.default_rng(seed).uniform(0, 10, 100))
        return h / h.sum().value

    saved = {}
    monkeypatch.setattr(csb.style, "save", lambda fig, dest, base: saved.update(fig=fig))
    sig = [(f"s{i}", one(i)) for i in range(n_sig)]
    bkg = [(f"b{i}", one(100 + i)) for i in range(3)]
    csb.draw(sig, bkg, {}, "x", {"label": "x"}, str(tmp_path), "", "")

    legend = saved["fig"].axes[0].get_legend()
    assert legend._ncols == ncol
    assert len(legend.get_texts()) == n_sig + 3
    plt.close(saved["fig"])


def test_samples_of_one_process_are_summed_after_scaling():
    """HT bins become one stack entry, each weighted by its own xs / sumw."""
    from suep_plot.results import merge_processes

    h = make_hist("qcd_lo", [25.0] * 4)
    h += make_hist("other", [25.0])
    h += make_hist("qcd_hi", [75.0] * 2)
    hists = {"h": h}
    sample_defs = {
        "qcd_lo": {"xs": 10.0, "process": "qcd", "process_label": "QCD", "color": "b",
                   "group": "background"},
        "other": {"xs": 1.0, "group": "background"},
        "qcd_hi": {"xs": 1.0, "process": "qcd", "color": "r", "group": "background"},
    }
    apply_xs_scaling(hists, sample_defs, {"qcd_lo": 4.0, "qcd_hi": 2.0, "other": 1.0},
                     lumi=0.001)
    members = merge_processes(hists, sample_defs)

    assert members == {"qcd": ["qcd_lo", "qcd_hi"]}
    assert list(sample_defs) == ["qcd", "other"]          # where its first bin was
    assert sample_defs["qcd"]["label"] == "QCD" and sample_defs["qcd"]["color"] == "b"
    assert "xs" not in sample_defs["qcd"]
    merged = hists["h"]
    assert list(merged.axes["dataset"]) == ["qcd", "other"]
    # 4 events x 10/4 in the low bin, 2 events x 1/2 in the high one
    assert list(merged[{"dataset": "qcd"}].values()) == pytest.approx([10.0, 1.0])
    assert list(merged[{"dataset": "qcd"}].variances()) == pytest.approx([25.0, 0.5])
    assert list(merged[{"dataset": "other"}].values()) == pytest.approx([1.0, 0.0])


def test_a_process_cannot_mix_signal_and_background():
    from suep_plot.results import merge_processes

    sample_defs = {"a": {"process": "p", "group": "background"},
                   "b": {"process": "p", "group": "signal"}}
    with pytest.raises(SystemExit, match="mixes"):
        merge_processes({"h": make_hist("a", [1.0])}, sample_defs)


def test_normalize_stack_keeps_the_stack_and_gives_it_unit_area(tmp_path, monkeypatch):
    from suep_plot import figures

    h = make_hist("a", [10.0] * 30)
    h += make_hist("b", [60.0] * 10)
    sample_defs = {"a": {"group": "background"}, "b": {"group": "background"}}
    drawn = {}

    def histplot(hists, **kwargs):
        drawn["stack"] = kwargs.get("stack")
        drawn["areas"] = [x.sum().value for x in hists]
        drawn["labels"] = kwargs.get("label")

    monkeypatch.setattr(figures.hep, "histplot", histplot)
    monkeypatch.setattr(figures, "_finish", lambda *a, **k: None)
    figures.plot_histogram(h, {"label": "x"}, sample_defs, str(tmp_path), "x",
                           unit_stack=True, formats=("png",))

    assert drawn["stack"] is True
    # the smaller sample first, i.e. at the bottom of the stack
    assert drawn["areas"] == pytest.approx([0.25, 0.75])
    assert drawn["labels"] == ["b", "a"]


def test_the_stack_total_gets_a_hatched_stat_band(tmp_path, monkeypatch):
    from suep_plot import figures

    h = make_hist("a", [10.0] * 30)
    h += make_hist("b", [60.0] * 10)
    sample_defs = {"a": {"group": "background"}, "b": {"group": "background"}}
    bands = []

    def band(ax, total, **kwargs):
        bands.append((total.sum().value, total.variances().sum(), kwargs))

    monkeypatch.setattr(figures, "draw_uncertainty_band", band)
    monkeypatch.setattr(figures, "_finish", lambda *a, **k: None)
    figures.plot_histogram(h, {"label": "x"}, sample_defs, str(tmp_path), "x",
                           formats=("png",))

    (area, var, kwargs), = bands
    assert area == pytest.approx(40.0)          # the stack total, not one sample
    assert var == pytest.approx(40.0)           # unit weights: sum w^2 = N
    assert kwargs["hatch"] and kwargs["label"] == figures.STAT_LABEL


def test_the_uncertainty_band_spans_one_sigma(monkeypatch):
    import matplotlib.pyplot as plt
    from suep_plot import figures

    h = make_hist("a", [10.0] * 4)[{"dataset": "a"}]
    fig, ax = plt.subplots()
    figures.draw_uncertainty_band(ax, h, color="red")
    (poly,) = ax.collections
    ys = poly.get_paths()[0].vertices[:, 1]
    assert ys.max() == pytest.approx(4 + 2) and ys.min() == pytest.approx(0.0)
    plt.close(fig)


def _import_signal_for_stack():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import signal_for_stack
    return signal_for_stack


def test_signal_for_stack_maps_each_population_to_its_background_cut():
    sfs = _import_signal_for_stack()

    assert sfs.stack_names("trig_met/csc_src_iso/csc_cluster_size") == [
        "trig_met/csc_iso/csc_cluster_size"]
    assert sfs.stack_names("trig_met/csc_src_in_jet/csc_cluster_size") == [
        "trig_met/csc_in_jet/csc_cluster_size"]
    # the cleaned and size categories keep their suffix
    assert sfs.stack_names("trig_dt/dt_src_on_muon_rpcbx0to2/dt_cluster_size") == [
        "trig_dt/dt_on_muon_rpcbx0to2/dt_cluster_size"]
    assert sfs.stack_names("trig_dt/dt_src_iso_rpcbx0to2_large/dt_cluster_size") == [
        "trig_dt/dt_iso_rpcbx0to2_large/dt_cluster_size"]
    # the per-event counts follow the same rule
    assert sfs.stack_names("trig_csc/csc_cluster_n_src_iso_me11lt1_intime_small") == [
        "trig_csc/csc_cluster_n_iso_me11lt1_intime_small"]
    # gen-matched without a population has no background with the same cuts
    assert sfs.stack_names("trig_met/csc_src/csc_cluster_size") == []
    assert sfs.stack_names("trig_met/csc_src_me11lt1_intime/csc_cluster_size") == []
    assert sfs.stack_names("trig_csc/csc_cluster_n_src_me11lt1_intime") == []
    # other event-level histograms keep their name; other cuts are not copied
    assert sfs.stack_names("trig_met/puppi_met") == ["trig_met/puppi_met"]
    assert sfs.stack_names("trig_met/csc_matched/csc_cluster_size") == []
    assert sfs.stack_names("trig_met/csc_srcx_iso/csc_cluster_size") == []


def test_signal_for_stack_keeps_only_background_names_with_the_same_binning():
    sfs = _import_signal_for_stack()

    def one(sample, n=2, hi=10.0):
        h = hist.Hist(hist.axis.StrCategory([sample], name="dataset", growth=True),
                      hist.axis.Regular(n, 0, hi, name="x"), storage=hist.storage.Weight())
        h.fill(dataset=sample, x=[1.0])
        return h

    sig = {"histograms": {"trig_met/csc_src_iso/a": one("sig"),
                          "trig_met/csc_src_iso/b": one("sig"),
                          "all/csc_src_iso/a": one("sig"),
                          "trig_met/puppi_met": one("sig")},
           "hist_defs": {"trig_met/csc_src_iso/a": {"per_object": True}},
           "samples": {"sig": {"group": "signal"}}, "sumw": {"sig": 1.0}}
    bkg = {"trig_met/csc_iso/a": one("bkg"),
           "trig_met/csc_iso/b": one("bkg", n=4),        # other binning
           "trig_met/puppi_met": one("bkg")}
    out, mismatched = sfs.relabel(sig, bkg)
    assert sorted(out["histograms"]) == ["trig_met/csc_iso/a", "trig_met/puppi_met"]
    assert mismatched == ["trig_met/csc_iso/b"]
    assert out["hist_defs"] == {"trig_met/csc_iso/a": {"per_object": True}}
    assert out["samples"] == {"sig": {"group": "signal"}} and out["sumw"] == {"sig": 1.0}
    # merging with the background puts the signal next to it in one histogram
    merged = out["histograms"]["trig_met/csc_iso/a"] + bkg["trig_met/csc_iso/a"]
    assert sorted(merged.axes["dataset"]) == ["bkg", "sig"]


def test_signal_for_stack_keeps_only_the_named_samples():
    sfs = _import_signal_for_stack()
    h = hist.Hist(hist.axis.StrCategory([], name="dataset", growth=True),
                  hist.axis.Regular(3, 0, 3, name="x"), storage=hist.storage.Weight())
    for sample, x in (("a", 0.5), ("b", 1.5), ("c", 2.5), ("c", 9.0)):
        h.fill(dataset=sample, x=[x])
    sig = {"histograms": {"r/v": h}, "hist_defs": {"r/v": {}},
           "samples": {"a": {}, "b": {}, "c": {}}, "sumw": {"a": 1, "b": 2, "c": 3},
           "nevents": {"a": 1, "b": 1, "c": 2}, "cutflow": {"a": {}, "b": {}, "c": {}}}
    out = sfs.keep_samples(sig, ["c", "a"])
    kept = out["histograms"]["r/v"]
    assert list(kept.axes["dataset"]) == ["c", "a"]
    assert kept[{"dataset": "a"}].values().tolist() == [1, 0, 0]
    assert kept[{"dataset": "c"}].values(flow=True).tolist() == [0, 0, 0, 1, 1]  # overflow kept
    assert out["sumw"] == {"a": 1, "c": 3} and sorted(out["samples"]) == ["a", "c"]
    assert sorted(out["nevents"]) == sorted(out["cutflow"]) == ["a", "c"]
    assert list(sig["histograms"]["r/v"].axes["dataset"]) == ["a", "b", "c"]  # input untouched
    # still adds to a background histogram (the axis metadata is kept as is)
    bkg = hist.Hist(hist.axis.StrCategory(["bkg"], name="dataset", growth=True),
                    hist.axis.Regular(3, 0, 3, name="x"), storage=hist.storage.Weight())
    bkg += kept
    assert sorted(bkg.axes["dataset"]) == ["a", "bkg", "c"]
    with pytest.raises(SystemExit):
        sfs.keep_samples(sig, ["a", "nope"])


def test_signal_for_stack_restyles_a_sample():
    sfs = _import_signal_for_stack()
    sig = {"histograms": {}, "samples": {"a": {"color": "red", "label": "A"}, "b": {}}}
    out = sfs.restyle_samples(sig, ["a:color=tab:green", "b:linestyle=--"])
    assert out["samples"] == {"a": {"color": "tab:green", "label": "A"},
                              "b": {"linestyle": "--"}}
    assert sig["samples"]["a"]["color"] == "red"                 # input untouched
    for bad in (["nope:color=red"], ["a:color"], ["a=red"]):
        with pytest.raises(SystemExit):
            sfs.restyle_samples(sig, bad)


def test_signal_for_stack_takes_the_background_axis_label():
    # boost-histogram refuses to add axes whose labels differ, and a signal
    # count is labelled "gen-matched" where the background says "isolated".
    sfs = _import_signal_for_stack()

    def one(sample, label):
        h = hist.Hist(hist.axis.StrCategory([sample], name="dataset", growth=True),
                      hist.axis.Regular(6, 0, 6, name="x", label=label),
                      storage=hist.storage.Weight())
        h.fill(dataset=sample, x=[1.0])
        return h

    sig = {"histograms": {"trig_met/csc_cluster_n_src_iso_x": one("sig", "gen-matched")},
           "hist_defs": {}}
    bkg = {"trig_met/csc_cluster_n_iso_x": one("bkg", "isolated")}
    out, mismatched = sfs.relabel(sig, bkg)
    h = out["histograms"]["trig_met/csc_cluster_n_iso_x"]
    assert mismatched == [] and h.axes["x"].label == "isolated"
    assert sig["histograms"]["trig_met/csc_cluster_n_src_iso_x"].axes["x"].label == "gen-matched"
    merged = bkg["trig_met/csc_cluster_n_iso_x"].copy()
    merged += h
    assert sorted(merged.axes["dataset"]) == ["bkg", "sig"]
