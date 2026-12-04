#!/usr/bin/env python3
"""Relabel a signal run's histograms so suep-plot overlays them on a background stack.

suep-plot draws ``group: signal`` samples as lines on the background stack, but
only in histograms of the same name.  The signal set fills its gen-matched
clusters per population as ``<sys>_src_<pop><suffix>`` (gen-matched AND in a
jet / on a muon / isolated), the background set as ``<sys>_<pop><suffix>``.
This script writes one pickle in which each of those signal histograms is
renamed to the background one with the same cuts:

    configs_src_signal                  configs_src_bkg_zb
    trig_met/csc_src_iso/X          ->  trig_met/csc_iso/X
    trig_met/csc_src_in_jet_me11lt1_intime/X
                                    ->  trig_met/csc_in_jet_me11lt1_intime/X
    trig_met/csc_cluster_n_src_iso_me11lt1_intime_small
                                    ->  trig_met/csc_cluster_n_iso_me11lt1_intime_small
    trig_met/puppi_met              ->  trig_met/puppi_met      (event-level: as is)
    trig_met/csc_src/X                  not drawn: no population cut

Only names the background run also has are written (the signal's 'all' region
and its extra variables would otherwise become signal-only figures), and only
where the binning agrees.  Then:

    python scripts/signal_for_stack.py <signal run> <background run> sig_stack.pkl
        [--samples clusters_llp clusters_llp_mdark12_temp1]   # only these signals
    suep-plot <background run> sig_stack.pkl -c configs/configs_src_bkg_zb --lumi 109.95
    suep-plot <background run> sig_stack.pkl -c configs/configs_src_bkg_zb --lumi 109.95 --normalize-stack

With --lumi the signal is drawn at xs x lumi (xs from datasets.yaml); with
--normalize-stack at unit area, like the stack.  List the background run first:
the region and cut labels on the figures come from the first pickle read.
"""
from __future__ import annotations

import argparse
import copy
import pickle
import re
import sys
from pathlib import Path

import hist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from suep_plot.results import load_results, merge_results, resolve_inputs  # noqa: E402

DEFAULT_POPULATIONS = ("in_jet", "on_muon", "iso")


def _src_pattern(prefix: str, populations) -> re.Pattern:
    pops = "|".join(re.escape(p) for p in populations)
    return re.compile(rf"^(?P<sys>csc|dt)_{prefix}src_(?P<pop>{pops})(?P<suffix>(_.+)?)$")


def stack_names(sig_name: str, populations=DEFAULT_POPULATIONS) -> list[str]:
    """The background histogram names a signal histogram is copied to.

    ``<sys>_src_<pop><suffix>`` goes to ``<sys>_<pop><suffix>``, one to one;
    a gen-matched histogram without a population (``<sys>_src<suffix>``) has
    no background counterpart with the same cuts and is left out.
    """
    parts = sig_name.split("/")
    if len(parts) == 3:
        region, cut, var = parts
        m = _src_pattern("", populations).match(cut)
        return [f"{region}/{m['sys']}_{m['pop']}{m['suffix']}/{var}"] if m else []
    if len(parts) == 2:
        region, var = parts
        m = _src_pattern("cluster_n_", populations).match(var)
        if m:
            return [f"{region}/{m['sys']}_cluster_n_{m['pop']}{m['suffix']}"]
        if re.match(r"^(csc|dt)_cluster_n_src", var):
            return []
        return [sig_name]
    return []


def _edges(h) -> list:
    """Bin edges of every axis except the dataset one."""
    return [tuple(ax.edges) for ax in h.axes if ax.name != "dataset"]


def _with_axis_labels_of(h, bkg_h):
    """A copy of *h* whose axis labels are *bkg_h*'s.

    boost-histogram only adds histograms whose axes agree in their labels too,
    and a signal count (``... gen-matched ...``) is labelled differently from
    the background one it is drawn with (``... in a jet ...``).
    """
    out = h.copy()
    bkg_axes = {ax.name: ax for ax in bkg_h.axes}
    for ax in out.axes:
        if ax.name != "dataset" and ax.name in bkg_axes:
            # The whole metadata (name, label): setting .label alone turns an
            # unset label ('') into the axis name, which does not merge either.
            ax.__dict__ = copy.deepcopy(bkg_axes[ax.name].__dict__)
    return out


def keep_samples(result: dict, samples) -> dict:
    """*result* with only *samples*: the dataset bins of every histogram and
    the per-sample tables (samples, sumw, nevents, cutflow)."""
    missing = [s for s in samples if s not in result.get("samples", {})]
    if missing:
        raise SystemExit(f"ERROR: not in the signal run: {', '.join(missing)}; "
                         f"it has {', '.join(result.get('samples', {}))}")
    out = dict(result)
    hists = {}
    for name, h in result["histograms"].items():
        dataset = h.axes["dataset"]
        if dataset.traits.overflow:
            raise SystemExit(f"ERROR: {name}: a dataset axis with an overflow bin")
        have = list(dataset)
        idx = [have.index(s) for s in samples if s in have]
        new_dataset = hist.axis.StrCategory([have[i] for i in idx], growth=True)
        new_dataset.__dict__ = copy.deepcopy(dataset.__dict__)  # see _with_axis_labels_of
        axes = [new_dataset if ax.name == "dataset" else ax for ax in h.axes]
        new = hist.Hist(*axes, storage=h.storage_type())
        pos = [ax.name for ax in h.axes].index("dataset")
        new.view(flow=True)[...] = h.view(flow=True).take(idx, axis=pos)
        hists[name] = new
    out["histograms"] = hists
    for key in ("samples", "sumw", "nevents", "cutflow"):
        if isinstance(result.get(key), dict):
            out[key] = {s: v for s, v in result[key].items() if s in samples}
    return out


def restyle_samples(result: dict, styles) -> dict:
    """*result* with sample styles overridden from ``SAMPLE:KEY=VALUE`` strings.

    suep-plot takes a signal's colour etc. from the pickle (the background
    set's samples.yaml does not list the signals), so this is where a signal
    gets a colour that the background stack does not already use.
    """
    samples = {name: dict(cfg or {}) for name, cfg in result.get("samples", {}).items()}
    for item in styles:
        sample, sep, rest = item.partition(":")
        key, eq, value = rest.partition("=")
        if not (sep and eq and key):
            raise SystemExit(f"ERROR: --style {item!r}: expected SAMPLE:KEY=VALUE")
        if sample not in samples:
            raise SystemExit(f"ERROR: --style {item!r}: no sample {sample!r}; "
                             f"there are {', '.join(samples)}")
        samples[sample][key] = value
    return {**result, "samples": samples}


def relabel(sig: dict, bkg_hists: dict, populations=DEFAULT_POPULATIONS):
    """(signal result with relabelled histograms, names skipped for binning)."""
    hists, defs, mismatched = {}, {}, []
    for name, h in sig["histograms"].items():
        for target in stack_names(name, populations):
            if target not in bkg_hists:
                continue
            if _edges(h) != _edges(bkg_hists[target]):
                mismatched.append(target)
                continue
            hists[target] = _with_axis_labels_of(h, bkg_hists[target])
            if name in sig.get("hist_defs", {}):
                defs[target] = sig["hist_defs"][name]
    out = {key: value for key, value in sig.items()
           if key not in ("histograms", "hist_defs")}
    out["histograms"] = hists
    out["hist_defs"] = defs
    return out, mismatched


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sig_out", help="signal run directory (or pickles)")
    p.add_argument("bkg_out", help="background run directory: which names exist, "
                   "and their binning")
    p.add_argument("output", help="pickle to write")
    p.add_argument("--samples", nargs="+", default=None,
                   help="signal samples to keep (default: all of the run's)")
    p.add_argument("--style", nargs="+", default=[], metavar="SAMPLE:KEY=VALUE",
                   help="restyle a signal for the stack only, e.g. "
                   "clusters_llp:color=black clusters_llp:linestyle=--")
    p.add_argument("--populations", nargs="+", default=list(DEFAULT_POPULATIONS),
                   help="populations <sys>_src_<pop> is matched against "
                   "(default: %(default)s)")
    args = p.parse_args(argv)

    if Path(args.output).exists():
        raise SystemExit(f"ERROR: {args.output} exists; give a new path")
    sig_files = resolve_inputs([args.sig_out])
    bkg_files = resolve_inputs([args.bkg_out])
    if not sig_files or not bkg_files:
        raise SystemExit("ERROR: no pickles found")
    # Every task pickle of a run holds the full list of histograms, so one of
    # the background's is enough for the names and edges.
    bkg_hists = load_results(bkg_files[0])["histograms"]
    sig = merge_results(sig_files)
    if args.samples:
        sig = keep_samples(sig, args.samples)
    if args.style:
        sig = restyle_samples(sig, args.style)

    out, mismatched = relabel(sig, bkg_hists, args.populations)
    with open(args.output, "wb") as handle:
        pickle.dump(out, handle)
    n_sig = len(sig["histograms"])
    print(f"{len(out['histograms'])} histograms from {n_sig} signal ones, "
          f"{len(out.get('samples', {}))} samples -> {args.output}")
    if mismatched:
        print(f"WARNING: {len(mismatched)} skipped, binning differs from the "
              "background's:")
        for name in mismatched:
            print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
