# Cluster ntuples (`suep-skim`)

Trying a new cluster selection should not mean clustering again. A run
spends most of its time *before* the fill: reading the MDSNano, overlaying
ZeroBias rechits, applying JEC/JER and clustering. `suep-skim` does that once
and writes the result as NanoAOD-style ROOT files. An `_ntuple` config set then
fills its histograms from those files, which is much faster.

## The two steps

```
MDSNano ──suep-skim──> cluster ntuple (EOS) ──suep-run -c configs/<set>_ntuple──> pickles
          lumi mask, prefilter,                cluster_isolation, selections,
          overlay, derive()                    histograms
```

1. **Skim** with a skim set, `configs_skim_src_bkg_zb_ca` or
   `configs_skim_src_signal_ca`. A skim set holds only what decides what goes
   into the ntuples: the samples, the overlay, the prefilter and its
   selections, the rechit preselection, and the `columns.yaml` parameters and
   steps. It has no histograms and no cluster selections, so it reads as the
   list of what the ntuples have applied. It extends no other set, so editing
   an analysis set cannot change a skim; do not edit it for a tag that
   exists.
   ```bash
   suep-submit --skim -c configs/configs_skim_src_bkg_zb_ca \
       -o /groups/hephy/cms/ang.li/suep_output/skim_src_bkg_zb_ca_v2 \
       --ntuple-dir root://eos.grid.vbc.ac.at//eos/vbc/experiments/cms/store/user/lian/MDSnano_clusters/src_bkg_zb_ca_v2 \
       --files-per-job 50 --time 08:00:00 --mem 16000 --dry-run
   ```
   Each array task runs `python -m suep_plot.cli skim` on its files. Every
   input file becomes `<ntuple-dir>/<sample>/<input stem>_<8 hex>.root`; the
   hex is a hash of the input path, so names never collide. Each file is
   written on the node's `$TMPDIR`, then `xrdcp`'d under a temporary name and
   renamed, so a file under its real name is always complete. A file that
   already exists is kept: a resubmitted task redoes only what is missing.
   `suep-submit --skim --force` (with `--overwrite` when `-o` already holds a
   run) remakes every file. An existing file is then replaced by an EOS
   atomic upload (`?eos.atomic=1`), which also never shows half a file. The task's pickle in `-o` is a manifest of
   what it wrote, so `suep-status -o <run>` and `--resubmit` work as usual.
   A background skim needs the overlay plans in `-o`, as `suep-run` does
   (`suep-overlay-plan`, or copy a run's `overlay/`).
2. **Fill** with the matching `_ntuple` set, exactly as any other run:
   ```bash
   suep-submit -c configs/configs_src_bkg_zb_ca_ntuple -o .../suep_output/<name> ...
   ```

For a one-file check:
`python -m suep_plot.cli skim -c <set> -o <dir> --ntuple-dir <dir> -s <sample> --file-range 0:1 --part 0`.

## The `_ntuple` sets

| set | reads | made by |
|---|---|---|
| `configs_src_bkg_zb_ca_ntuple` | `MDSnano_clusters/src_bkg_zb_ca_v2/<sample>` | `configs_skim_src_bkg_zb_ca` |
| `configs_src_signal_ca_ntuple` | `MDSnano_clusters/src_signal_ca_v2/<sample>` | `configs_skim_src_signal_ca` |
| `configs_src_signal_nooverlay_ca_ntuple` | the same signal ntuples | `configs_skim_src_signal_ca` |

The version-1 ntuples (`src_bkg_zb_ca_v1`, `src_signal_ca_v1`, made 2026-12-14/16
with the analysis sets `configs_src_bkg_zb_ca` / `configs_src_signal_ca`)
have no rechit `clusterIdx` and none of the depth-profile fields, and their
clusters carry an isolation (`drJet`, `drMuon`) that every read remakes; the
sets read the version-2 ones (submitted 2026-12-16), whose skim does not run
`cluster_isolation`.

Each set has `set.yaml` (`extends:` the analysis set whose cuts it uses), its own
`samples.yaml` (`ntuple: true` and the ntuple directory per sample), and its own
`columns.yaml` (`cached_clusters: true`, `steps: [cluster_fields, cluster_isolation]`).
Everything else is inherited. **To try other cluster cuts, copy
`selections.yaml` and/or `histograms.yaml` into the `_ntuple` set and edit
them there.**

One signal skim serves both signal sets. It is made by `configs_skim_src_signal_ca`,
which runs the truth steps and has the looser prefilter (`noise_filters`).
Both signal reading sets apply the background's trigger prefilter
(`(trig_met | trig_csc | trig_dt) & noise_filters`) as they read: the
nooverlay set always did, `configs_src_signal_ca` since 2026-12-16.
The background skim set also keeps `muon_sel_foriso` / `jet_sel_foriso`:
the overlay's DataClean removes the ZeroBias rechits near the ZeroBias
event's jets and muons passing them.
The nooverlay set applies its own trigger prefilter when it reads.

## What a reading set may change, and what it may not

- **Free to change:** every selection and histogram on clusters, jets, muons,
  rechits, `llp`, ...; the prefilter, as long as it is the same as or
  tighter than the skim's (the run prints the skim's); and the isolation
  objects `muon_sel_foriso` / `jet_sel_foriso`. `cluster_isolation` runs at
  read time, on the stored, already corrected jets: a version-2 ntuple
  stores no isolation.
- **Fixed by the ntuple:** the clustering (`columns.yaml` parameters), the
  rechit preselection (`*_rechit_forclustering`), the ZeroBias pairing and
  DataClean, JEC/JER, and the LLP truth fields. The run reads each ntuple's
  `provenance` and **stops** if the set's parameters or rechit preselection
  differ from the ones recorded there. With `cached_clusters: true` only the
  steps `jet_id`, `cluster_fields` and `cluster_isolation` are allowed.
  `jerc` would correct the jets a second time, and the others would rebuild
  what the ntuple holds. Changing any of these needs a new skim under a new
  tag.
- **New cluster variables need no new skim (ntuple version 2).** From
  version 2 every rechit carries `clusterIdx`, the index of the cluster it
  went into (-1: dropped by the preselection, or in no cluster). The step
  `cluster_fields` rebuilds every field the clustering derives from the hits
  (position, shape, depth profile, time, truth match) from those indices,
  with the current `custom/clustering.py`, so a field added there reaches the
  `_ntuple` sets without a re-skim. It is in the `steps:` of the three `_ntuple`
  sets since 2026-12-22 (`[cluster_fields, cluster_isolation]`), for the station
  valley fields; drop it when no field newer than the ntuple is filled. It costs about a third of clustering again (0.7-1.2 s
  per 1000 events). The RPC match (`rpc_mode: match`) is kept as stored;
  `cluster_isolation` remakes the isolation. A version-1 ntuple is still read,
  but not with `cluster_fields`, and it lacks fields added since it was made
  (the depth-profile fields of 2026-12-16).

## What is in a file

- `Events`: the events that passed the skim set's prefilter, minus the
  collections no study reads (`skim.DROPPED`, `skim.DROPPED_PREFIXES`):
  SUEPGenPart, GenPart, segments, PFCand, FatJetPFCand, TrigObj, L1*, LHE*,
  PSWeight, SubJet, SubGenJetAK8, GenJetAK8, TrackGenJetAK4, SV, FsrPhoton,
  TauProd, SoftActivityJet*, LowPtElectron, boostedTau, and the extra MET
  flavours. Everything else is kept. That includes every rechit collection:
  the overlaid ones with `fromZeroBias`, and `<coll>MC` / `<coll>ZB` with
  `cleanKeep` / `dataCleanKeep`. It also includes the corrected `Jet` (with
  `tightId`, `tightLepVetoId`), the rebuilt `PuppiMET`, `cscCluster`,
  `dtCluster`, `llp` (signal) and `overlay` (background). From version 2 the
  rechits the clustering read carry `clusterIdx` (int16): `cscRechits` and
  `dtRecHits`, and `rpcRecHits` under `rpc_mode: separate` / `merge` (into
  `dtCluster` for a barrel rechit, `cscCluster` for an endcap one).
- `Counts`: one row per input file with `n_read`, `n_total` (after the lumi
  mask), `sumw` (genWeight before the prefilter) and `n_kept`. The reading
  run takes `sumw`, `nevents` and the cutflow's `total` (and `read`) from
  here, so the normalisation is that of the whole input. The cutflow's
  `prefilter` row (or `skim_prefilter`, when the reading set has no prefilter)
  counts the events in the ntuple. For a reading set with corrections or
  reweights, the weighted `total` is the plain genWeight sum.
- `provenance`: JSON that records the set, its file fingerprint, the git
  commit, the parameters and steps, the rechit preselection, the prefilter,
  the lumi mask, overlay.yaml with the plan seed, the input file, the drop
  list and (version 2) the SHA-1 of the CSC layer-plane table.

Two layout details, both handled in `skim.py`:
- A doubly-jagged cluster field (`matchedLLPIdxAll`, `matchedLLPHitsAll`) is
  stored as `<Coll>_<field>Count` plus a flat collection
  `<Coll>Nested<field>_value`. `derive()` rebuilds it when reading, so
  `events.cscCluster.matchedLLPIdxAll` looks the same as in a direct run.
- Event-level derived columns with `_` in the name (`n_jet_sel_foriso`) are
  not stored, because NanoAODSchema would read them as a collection `n`.
  `cluster_isolation` makes them again.

## Parity

On 2026-12-11 a direct run and a skim-then-read run were compared on one file
each:
- signal `clusters_llp` through `configs_src_signal_ca` (5976 histograms) and
  through `configs_src_signal_nooverlay_ca` (2640);
- `qcd_ht400to600` (61 events kept) and `zvv_ht200to400` (1748 kept), both
  with the ZeroBias overlay (Dec 3 plans), through the CA background set
  (2640 histograms each).

Every histogram (values and variances), `sumw`, `nevents` and every cutflow
row agree bit for bit.

`sumw` is summed in float64 (since 2026-12-11) so that this holds.
`genWeight` is float32: summed in float32, its total depended on where the
chunks split (coffea splits a file evenly, the skim by `--chunk-size`), and
the two disagreed at about 1e-7. Because of this change, a new direct run's
`sumw` can differ from that of older pickles at that level.

Measured sizes and times:
- Size: 13.6 kB/event for signal, and 13.8 kB/event for zvv_ht200to400 with
  the overlay. The rechits dominate: the `<coll>ZB` copies alone are 4.5
  kB/event.
- Speed per file: signal_ca 123 s direct vs 49 s from the ntuple;
  qcd_ht400to600 23 s vs 8 s.
