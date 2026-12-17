# Configuration reference

A **config set** is a directory of YAML files describing one study. `suep-run`,
`suep-submit` and `suep-plot` take it with `-c`:

```
configs/configs_mds_signal/
├── set.yaml             # optional: parent set, one-line description, abstract
├── samples.yaml         # which datasets to run (from ../../datasets.yaml)
├── histograms.yaml      # what to fill: regions -> cuts -> variables
├── selections.yaml      # named event- and object-level cuts
├── corrections.yaml     # correctionlib scale factors
├── reweights.yaml       # event-/object-level reweighting
├── derived_plots.yaml   # efficiencies, ratios, profiles ... at plot time
├── columns.yaml         # derive() parameters and steps -- see derived-columns.md
├── variables.yaml       # optional: this set's overrides of the variable catalog
└── overlay.yaml         # optional: rebuild the MC muon rechits (ZeroBias overlay)
```

Every file is read by `src/suep_plot/config.py`, so the directives below mean
the same thing in all of them. To see what a set really defines once
everything is inherited and expanded:

```bash
suep-config show configs/configs_mds_signal --grep cluster_size
suep-config check configs/configs_mds_signal      # references, then every expression
```

---

## Config sets and inheritance

### `set.yaml`

```yaml
extends: ../configs_mds          # every file this set does not have comes from there
description: "configs_mds with the standard MDS clustering: min cluster size 50"
abstract: true                   # bases only: never run on their own
```

- **`extends`** -- any config file missing from the set behaves as
  `_extends: <parent>`. A set that changes one setting is therefore two files:
  `set.yaml` and the file that differs (see `configs/configs_mds_minpts50/`).
  A file the set *does* have keeps its own meaning: start it with
  `_extends: <parent>` to change only part of the parent's file, or it
  replaces the parent's file entirely (`suep-config check` warns about this).
  That is also how a variant switches off something its parent has: an
  `overlay.yaml` with nothing but comments means "no overlay", and a
  `samples.yaml` without `_extends` replaces the parent's samples (see
  `configs/configs_src_signal_ca/`).
- **`description`** -- listed when `-c` names something that is not a set.
- **`abstract`** -- marks a set that only exists to be extended;
  `suep-run` / `suep-submit` refuse it. No shipped set uses it any more.

### How the shipped sets are laid out

There are no shared bases: every study set is **self-contained** and states
all of its histograms, selections and `derive()` settings itself (since
2026-11-17; the former `common`, `common_gen` and `common_clustersrc` bases
were expanded into the sets). The only inheritance left is a *variant* of
another study, which names that study and overrides what differs:

```
configs_mds/                  reco cluster plots, inclusive
  ├── configs_mds_minpts50/   set.yaml + columns.yaml (min cluster size 50)
  ├── configs_mds_sigonly/    the two signal points only
  ├── configs_g4compare/      pre/post Geant4 fix
  └── configs_smoke/          one file, two histograms
configs_mds_signal/           + LLP collection, truth cuts, efficiency chain
  └── configs_mds_rpcmerge/   rpc_mode: merge
configs_mds_data/             + the isolation cuts
  └── configs_mds_rpcmerge_data/
configs_mds_src_bkg/          cluster sources: three populations x four event regions
  ├── configs_mds_src_dy/     the same on DY (set.yaml + samples.yaml)
  └── configs_mds_src_bkg_zb/ muon rechits overlaid from ZeroBias (+ overlay.yaml, overlay region)
configs_mds_gen, _cosmics, _objects, _trigger, configs_mds_src_signal,
  _src_zerobias, _src_cosmics, configs_dy_noise,
  configs_noise_cleaning      (standalone; the last checks overlay.yaml's cleaning)
configs_src_bkg_zb, configs_src_signal
                              (standalone pair, 2026-12-03: configs_mds_src_bkg_zb
                               written out without extends, and a copy of
                               configs_mds_src_signal; same expanded definitions)
configs_mds_ca                (standalone copy of configs_mds, 2026-12-04:
                               cluster_algorithm: ca, + strip/wire/CMSSW CSC times)
configs_LLPrecoeff_CA         (standalone copy of configs_mds_gen, 2026-12-04:
                               cluster_algorithm: ca; LLP reco efficiency)
configs_src_bkg_zb/, configs_src_signal/, configs_src_signal_nooverlay/
  └── <set>_ca/               set.yaml + columns.yaml (cluster_algorithm: ca),
                              2026-12-06: the same populations under CA clustering
configs_signal_matched        (standalone, 2026-12-09: gen-matched CSC/DT clusters
                               and per-event LLP / cluster counts, 12 signal points,
                               one region, no selection)
  └── configs_signal_matched_ca/  set.yaml + columns.yaml (cluster_algorithm: ca)
```

The sets still in `configs/` (all of the above are in `configs_archive/`)
are built around one standard set, the CA background set. Since 2026-12-16
the two signal sets are its variants rather than standalone copies:

```
configs_src_bkg_zb_ca/        standalone: SM backgrounds + ZeroBias overlay, CA clustering
  │                           on preselected CSC rechits, three trigger regions
  ├── configs_src_signal_nooverlay_ca/
  │                           its histograms and cuts on the six signal points, no
  │                           overlay: own samples.yaml, an empty overlay.yaml and
  │                           selections.yaml (minus overlay_*); the rest inherited
  ├── configs_src_signal_ca/  gen-matched clusters, twelve signal points: own
  │                           samples.yaml, an empty overlay.yaml, columns.yaml
  │                           (+ the truth steps), selections.yaml (+ <sys>_cluster_src,
  │                           minus overlay_*), and full histograms / variables /
  │                           derived_plots of its own: the background's regions,
  │                           prefilter and categories with the gen-match on each,
  │                           plus the inclusive <sys>_src
  └── configs_src_bkg_zb_ca_ntuple/   the same, read from the cluster ntuples
configs_src_signal_ca/ ──── configs_src_signal_ca_ntuple/            (docs/ntuples.md)
configs_src_signal_nooverlay_ca/ ──── configs_src_signal_nooverlay_ca_ntuple/
```

A change to the background set's clustering, rechit preselection or cuts
therefore reaches both signal sets, and their `_ntuple` sets. Its
`histograms.yaml` (and `variables.yaml`, `derived_plots.yaml`) reaches the
nooverlay set too, so each signal there is filled exactly like the
background; `configs_src_signal_ca` keeps its own.  Renaming a selection in
the background set breaks a signal set that still uses the old name: run
`suep-config check --static` on all of them after such an edit.

What used to be shared is now repeated, so keep it in step by hand when it
changes: the clustering parameters (`columns.yaml`), the prompt-object and
isolation selections, and the cluster variable lists of sets that are
compared. Nothing checks that these agree.
Sets with gen-level fills add the four truth steps to `steps:`; a set without
them does not pay for them, and `events.llp` being absent is what makes a
stray gen expression fail at startup instead of filling empty.

---

## Directives

Five keys are understood in **every** config file. They are directives, not
definitions: like any `_`-prefixed key they never become a histogram, a
selection or a sample. An unknown `_` key (a typo like `_extend:`) is an
error, as is a file that is not valid YAML.

### `_extends` -- inherit the same file from another set

```yaml
_extends: ../configs_mds_signal

some_selection: null            # drop an inherited definition
regions:
  csc:
    objects:
      iso_muon: {cut: csc_cluster_iso_muon, vars: [csc_cluster_size]}   # add a cut
```

The same-named file from the other set is loaded first and this file's keys are
merged over it: **mappings merge deeply, lists are replaced, `null` deletes**.
Chains are followed, a list of parents is merged left to right, and a cycle is
an error.

### `_repeat` and `_axes` -- write a per-system family once

```yaml
_axes:
  systems:
    - {SYS: csc, SYSU: CSC}
    - {SYS: dt,  SYSU: DT}

_repeat:
  - over: systems                 # or an inline list of mappings
    defs:
      <SYS>_cluster_matched: "events.<SYS>Cluster.matched"
```

- The sigil is `<NAME>`, **not** `{NAME}` -- the labels are full of LaTeX braces.
- Substitution reaches keys and every string leaf, including inside lists.
- A value that is *exactly* one placeholder keeps the substituted **type**, so
  `hi: <HI>` with `HI: 500` stays the integer 500.
- Axes are inherited through `_extends`; a `regions:` block may hold its own
  `_repeat` (see below).
- A generated name colliding with an explicit definition is an error.

### `_include` -- merge in a shared fragment

```yaml
_include: [../_shared/cuts.yaml]
```

Definitions from the named files are merged in, then this file's keys over them.
Unlike `_extends`, which follows the config *set*, an include names one file.
No shipped set uses it.

### `_registry` -- select from a pool

What `samples.yaml` does with the central dataset registry:

```yaml
_registry: ../../datasets.yaml

suep_mDark2_temp1:                     # take the registry entry verbatim
suep_mDark2_temp2: {color: "tab:red"}  # ... with these keys overridden
signal_alias:
  _from: suep_mDark2_temp1             # base it on a differently-named entry
  label: "the same data, another name"
```

`_registry` and `_include` mean opposite things for an entry with no value: an
include *merges*, so `name:` deletes; a registry is a pool you *select* from, so
`name:` takes.

The up-to-date check of `suep-run` follows all of these (and `set.yaml`), so
editing an inherited or included file reprocesses every set that reads it.

---

## The variable catalog: `variables.yaml`

Every variable a histogram can plot, written once at the repo root:

```yaml
csc_cluster_size: {expression: events.cscCluster.size, bins: [50, 0, 500], label: 'CSC cluster $N_{\mathrm{hits}}$', log_y: true}
llp_decay_r:      {expression: events.llp.decayR, bins: [60, 0, 1200], label: 'LLP decay $r$ [cm]'}
llp_pt:           {expression: events.llp.pt, edges: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50], label: 'LLP $p_T$ [GeV]'}
```

| Key | Meaning |
|---|---|
| `expression` | what is filled (see [Expression language](#expression-language)) |
| `bins: [n, lo, hi]` or `edges: [...]` | the default binning |
| `label` | the axis title |
| `log_x`, `log_y`, `flow`, `rebin`, `blind`, `xlim` | optional display defaults of its 1D histograms |
| `mc_only: true` | the variable reads simulation truth (`events.Pileup`, gen particles, ...): its histograms are neither filled nor checked for a sample with `is_data: true`, which is then simply absent from those plots |

Anything else is an error. A histogram names the variable and overrides any of
these for itself. A config set can retune a default for all of its histograms
in its own `configs/<set>/variables.yaml`, merged over the global file (and
inherited through `_extends` / `set.yaml` like every other file):

```yaml
# configs/configs_xyz/variables.yaml
llp_decay_r: {bins: [90, 0, 900]}       # every histogram of llp_decay_r follows
llp_pt: {bins: [50, 0, 50]}             # bins replaces the inherited edges (and edges replaces bins)
my_new_variable: {expression: "events.llp.pt / events.llp.energy", bins: [50, 0, 1], label: '$p_T/E$'}
```

---

## `histograms.yaml`

### Regions: event cuts → object cuts → variables

Most histograms are written as a **region tree**:

```yaml
regions:
  csc:                                      # region
    label: CSC clusters                     # shown on the figures (default: the name)
    evt_sel: [has_csc_cluster]              # event-level cuts, AND-ed (may be omitted)
    evt_vars: [csc_cluster_n]               # filled once per event after the event cuts
    objects:                                # object-level cuts -> variables
      all:                                  # no cut: every cluster
        vars: &csc_vars
          - csc_cluster_size
          - csc_cluster_eta
          - {var: csc_cluster_rpc_bx, selections: [csc_cluster_has_rpc]}
          - {name: csc_cluster_dr_muon_vs_jet, x: csc_cluster_dr_muon, y: csc_cluster_dr_jet}
      iso_muon:
        cut: csc_cluster_iso_muon           # one selection, or a list (AND-ed)
        label: muon-isolated
        vars: *csc_vars                     # YAML anchors reuse a list in one file
```

Each entry becomes one histogram named **`<region>/<cut>/<variable>`**
(`csc/iso_muon/csc_cluster_size`), or `<region>/<variable>` for `evt_vars`.
The name is also the figure's folder: `plots/csc/iso_muon/csc_cluster_size.png`.

- **Selections** of a histogram: the region's `evt_sel`, then the cut's `cut`,
  then the entry's own `selections` (all AND-ed).
- **Per object or per event** is read off the expression: a variable with one
  entry per object (`events.cscCluster.size`) fills once per object passing the
  cuts. A per-event variable takes event-level selections only: under an
  object-level one it is an error (see [`selections.yaml`](#selectionsyaml) for how to
  write "has a passing object").
- **Labels**: the x-axis title is the variable's; the region and cut labels go
  on the figure ("CSC clusters · muon-isolated"). A cut's label defaults to its
  name, except `all`.

An **entry** is one of:

| Entry | Histogram |
|---|---|
| `csc_cluster_size` | the catalog variable, 1D, leaf name = the variable |
| `[llp_decay_absz, llp_decay_r]` | 2D, x and y from the catalog, leaf `llp_decay_absz_vs_llp_decay_r` |
| `{var: llp_pt, bins: [50, 0, 50], log_y: true}` | 1D with overrides |
| `{name: llp_decay_rz, x: llp_decay_absz, y: {var: llp_decay_r, bins: [60, 0, 900]}}` | 2D with a name and a per-axis override |
| `{var: x, selections: [...], weight: ...}` | extra cuts or a weight for this histogram only |

An entry always names catalog variables: a new expression goes into
`variables.yaml` (the global catalog, or the set's own), never onto the entry.
What an entry may override is the binning (`bins: [n, lo, hi]`, `lo`, `hi`,
`edges`) and `label` of its axis, plus `selections`, `weight` and the
plot-time keys below. In a 2D entry the binning and label go inside `x:` /
`y:`. Giving `edges` replaces the variable's `bins`, and the other way round.
The same variable listed twice under one cut needs a `name:` for one of them.

Regions are the only way to define a histogram: a top-level entry outside
`regions:` is an error, and so is `variants:` -- what used to be a variant is
an object cut of the region.

**Inheritance.** Regions merge deeply, so a child set adds a cut to an
inherited region with one entry, or deletes one with `<cut>: null`. A `vars`
list is replaced, not appended: to change one variable of an inherited cut,
restate its list. `evt_vars: []` clears an inherited list.

A per-system family of regions can be written once with a `_repeat` inside
`regions:` (using the file's `_axes`).

### `prefilter` -- process only events passing a selection

```yaml
prefilter: "(trig_met | trig_csc | trig_dt) & noise_filters"   # top level, next to regions:
```

A boolean expression over selection names, written out: names from
`selections.yaml`, `&`, `|`, `~` and parentheses, nothing else. Only events
passing it are processed. The others are dropped as soon as they are read,
before the overlay, the derived columns and the clustering, so every region
applies the prefilter on top of its own `evt_sel` and cuts. A region with no
cut of its own (`all`) then holds the prefiltered events.

- **The selections must work on the events as read**: stored branches only
  (trigger bits, `Flag_*`), not derived columns. They are event-level. A name
  that is not in `selections.yaml` is an error.
- **Counts.** `sumw`, the event count and the cutflow's `total` still cover
  every event read, so the normalization is unchanged. A `prefilter` row
  counts the kept events, and every other cutflow row counts among the kept
  events only. With a prefilter, the weighted `total` is the `genWeight` sum,
  without corrections or reweights.
- **The overlay pairs are unchanged:** a ZeroBias partner follows from the MC
  entry number, not from the position in the filtered chunk.
- `prefilter: null` in a child set removes an inherited one.

`configs_mds_src_bkg_zb` uses the expression above (about 8% of the
background events pass one of its triggers); `configs_mds_src_signal` uses
`prefilter: noise_filters`. `noise_filters` is the eight MET / noise filter
flags, all required.

### Histogram keys

Fill-time keys (changing them needs `suep-run` again): the variable's
`expression`, the binning, `selections`, `weight`.

Plot-time keys (take effect on the next `suep-plot`, **no reprocessing**):

| Key | Default | Effect |
|---|---|---|
| `label` (`label_x`, `label_y`) | name | axis titles |
| `annotation` | region · cut | text on the figure |
| `blind` | `false` | don't draw data |
| `xlim` | -- | `[lo, hi]`: draw only this x range (1D). Both must be bin edges of the filled axis; the entries outside join the under/overflow, so `flow` decides whether they are folded into the edge bins or dropped |
| `rebin` | -- | merge N adjacent bins (1D; after `xlim`) |
| `flow` | `sum` | fold under/overflow into the edge bins; `none` drops it |
| `log_x` / `log_y` / `log_z` | `false` | log axes / colour scale |

Besides these, an entry takes `name`, `var` (or `x` and `y`) and the axis
overrides `bins` / `lo` / `hi` / `edges` / `label`. Any other key is an error,
so a misspelled `selections:` cannot silently drop the cut.

Whether a histogram fills once per object or once per event is read off the
variable's expression (jagged = per object); there is no key for it.

---

## `selections.yaml`

Named boolean cuts. A selection is just its expression, or a mapping when it
needs a `label` or a `collection`:

```yaml
has_csc_cluster: "ak.num(events.cscCluster) >= 1"      # one entry per event

csc_cluster_iso_muon: "events.cscCluster.drMuon >= 0.4" # one entry per cluster

muon_sel_foriso:                                        # read by the isolation step
  collection: Muon
  label: 'loose muon, $p_T > 10$ GeV'
  expression: "(events.Muon.pt > 10) & (abs(events.Muon.eta) < 2.4) & events.Muon.looseId"
```

Whether a selection is event- or object-level is read off its mask (one entry
per object = object-level); a `level:` key is accepted but must agree.
Object-level selections filter the objects a per-object histogram fills.
Listing one on a per-event histogram (or in a region's `evt_sel:`, with
`evt_vars` variables) is an error, caught by `suep-config check` and before
any file is processed: an object mask says which objects pass, not which
events. Write the event-level cut as a selection of its own, from the mask's
column:

```yaml
has_muon_sel: "ak.any(events.muon_sel_foriso, axis=1)"   # event-level
```

A selection that reads a branch some files do not have fails the run, as any
expression does. The exception is `missing: false`: an absent branch then
makes the cut False for every event of that file. It exists for trigger
paths, which NanoAOD writes only for runs whose menu had them:

```yaml
trig_dt: {expression: events.HLT.L1MET_DTCluster50, missing: false}
```

Only an absent field is forgiven; any other error still stops the run. An OR
of several paths fails as a whole when one of them is absent.

### Selections as columns

Every selection is also attached to `events` as a **column of its own name**,
so any expression can reach the mask instead of restating the cut:

```yaml
# variables.yaml
n_electron_sel: {expression: "ak.sum(events.electron_sel, axis=1)", bins: [6, -0.5, 5.5], label: '$N_{e}$'}
```

| Want | Expression |
|---|---|
| how many objects pass | `ak.sum(events.electron_sel, axis=1)` |
| does any object pass | `ak.any(events.electron_sel, axis=1)` |
| an event-level mask | `events.high_met` -- already flat |

- Attached **after** the `custom/` derived columns, so a selection over a
  derived collection (`events.cscCluster.matched`) becomes a column too.
- Missing values become `False`.
- Selections may read each other's columns in any order.
- A selection whose name is already a field of `events` is skipped with a
  message: a selection named `Jet` must not redefine the collection.

---

## `samples.yaml` and `datasets.yaml`

Datasets are defined once in [`datasets.yaml`](../datasets.yaml); each set's
`samples.yaml` selects from it with `_registry` (see above).

```yaml
dy_2mu_50to120:
  files:                       # files, globs or directories, local or xrootd
    - root://eos.grid.vbc.ac.at//eos/vbc/experiments/cms/store/user/.../MDSnano/...
  tree: Events                 # default: Events
  is_data: false
  xs: 1.0                      # pb, for --lumi; 1.0 here is a placeholder
  label: 'DY$\to2\mu$ (50-120)'
  color: tab:orange
  linestyle: "--"              # optional
  group: background            # signal / background (data via is_data)
  scale: 100                   # optional: draw signal x100
  max_files: 1000              # optional: the first N files only
  files_per_job: 25            # optional: suep-submit's shard size for it
  process: qcd                 # optional: the physics process this dataset is one bin of
  process_label: QCD multijet  # optional: the label of that process
```

A data sample can carry `lumi_mask: lumimasks/<certification>.json` (a path
absolute or relative to the repository): only the certified lumi sections are
processed, cut before the derived columns are computed. Its cutflow then
starts with `read` (events read) ahead of `total` (events kept). `suep-config
check` reports a mask that does not exist or sits on a simulated sample.
`lumimasks/` holds copies of the DQM JSONs, so a run does not follow cvmfs'
moving `latest` link.

`process` is for a process split into HT or jet-multiplicity bins, each a
dataset with its own `xs`. `suep-plot --lumi` scales every bin by its own
`xs × lumi / sumw` and then sums the samples sharing a `process` into one
sample named after it: one stack entry, labelled `process_label`, with the
colour and group of its first bin. Without `--lumi` the bins cannot be added
and are drawn one by one. The members of a process must share `group` and
`is_data`. The cutflow tables stay per dataset.

A directory is walked recursively for `*.root` (over xrootd too). Empty
(0-byte) files, which a failed transfer leaves behind and which can never be
opened, are skipped with a warning naming them (a single `root://` file given
by name is not checked). `suep-submit`
freezes the resolved file list per task at submission time. `group` drives the
styling: `background` stacked, `signal` overlaid, `is_data` points. Every MC
`xs` in the MDS sets is the placeholder `1.0`, so never pass `--lumi` to them
(`suep-plot` warns).

---

## `corrections.yaml`

Scale factors through coffea's tooling. An empty file means no corrections;
they apply to simulation only, unless `samples:` says otherwise. A correction
that fails to load stops the run.

```yaml
pileup:
  file: "auto:LUM/2024_Summer24/puWeights.json.gz"
  name: "Collisions2024_goldenJSON"
  inputs: ["events.Pileup.nTrueInt", "'nominal'"]
  kind: event_weight
  apply_to: all
```

| Field | Required | Description |
|-------|----------|-------------|
| `file` | yes | correctionlib `.json(.gz)`, or `auto:POG/year/file` (resolved from `$CORRECTIONLIB_DATA`, then cvmfs jsonpog-integration). |
| `name` | yes | Correction name inside the JSON. |
| `inputs` | yes | Expressions passed to the evaluator **in the order the correction declares its inputs**. Bare string literals like `"'nominal'"` select a systematic/category axis. |
| `kind` | no | `event_weight` (default; one weight per event) or `object_sf` (one SF per object; per-event weight = product over objects). |
| `apply_to` | no | `all` (default) or a list of sample groups. Simulation only. |
| `samples` | no | Explicit sample list: overrides `apply_to`, and is the only way to reach data. |
| `fill_only` | no | `true`: keep it out of the event weight; it is applied only where a histogram sets `weight: "@<name>"`. |

**A scale factor on the objects of a plot.** By default an `object_sf` reaches
every histogram as one number per event, the product over the event's
objects. To weight each object of a per-object histogram with its own factor,
name the correction as that histogram's weight and mark it `fill_only`:

```yaml
# corrections.yaml
muon_id_sf:
  file: "auto:MUO/2024_Summer24/muon_Z.json.gz"
  name: "NUM_LooseID_DEN_TrackerMuons"
  inputs: ["abs(events.Muon.eta)", "events.Muon.pt", "'nominal'"]
  kind: object_sf
  fill_only: true

# histograms.yaml, in a region
objects:
  all:
    vars:
      - {var: muon_pt, weight: "@muon_id_sf"}      # each muon, its own factor
evt_vars:
  - {var: puppi_met, weight: "@muon_id_sf"}        # per event: the product
```

- The weight must be over the same collection as the histogram's variable.
- On a sample the correction is not meant for (data, or a group not in
  `apply_to`) the weight is 1, so the same histogram fills for every sample
  of the set.
- Without `fill_only: true` the factor is in the event weight as well and the
  histogram counts it twice (the run warns).
- A name cannot be both a reweight and a correction.

---

## `reweights.yaml`

Analysis-level **reweighting** -- flatten a spectrum, match MC kinematics to
data, emulate a trigger turn-on. Weights multiply into the event weight
alongside genWeight and the scale factors, so they also show up in cutflows
and `--lumi` scaling. Config errors here are fatal.

```yaml
soft_met_weight:                       # expression -> weight per event
  expression: "1.0 / (1.0 + events.PuppiMET.pt / 200.0)"
  apply_to: [background]

jet_eta_flat:                          # object-level: product over objects
  expression: "1.0 + 0.05 * abs(events.Jet.eta)"
  level: object

ht_shape:                              # binned map, looked up in `variable`
  variable: "ak.sum(events.Jet.pt, axis=1)"
  edges: [0, 100, 200, 400, 800, 2000]
  weights: [1.25, 1.10, 1.00, 0.90, 0.75]
  clamp: true
  apply_to: [background]

ht_dataMC:                             # map file generated by suep-reweight
  file: ht_map.yaml
  apply_to: [background]
```

| Field | Default | Description |
|-------|---------|-------------|
| `expression` | -- | NanoEvents expression → weight (event-level scalar, or jagged with `level: object`). |
| `variable` (+ `edges`, `weights`) | -- | 1D binned lookup. 2D: `variable_x/variable_y`, `edges_x/edges_y`, nested `weights`. |
| `file` | -- | Load map fields from another YAML, relative to the reweights.yaml that names it; entry keys override. |
| `level` | `event` | `object`: one weight per object, event weight = product over objects. |
| `apply_to` | `all` | Sample groups to reweight. Simulation only. |
| `samples` | -- | Explicit sample list: overrides `apply_to`, and is the only way to reach data. |
| `clamp` | `false` | Binned maps: out-of-range values use the nearest bin (default: weight 1 outside). |
| `fill_only` | `false` | Don't apply globally; only where a histogram sets `weight: "@<name>"`. |

A histogram's `weight` may be a jagged expression or a `"@<name>"`
reference to a map here (or to a correction, see above): for per-object histograms each object carries its own weight, for
per-event histograms the per-object weights are multiplied. Mark such maps
`fill_only: true` or the weight is applied twice (the run warns). A `"@<name>"`
weight follows the same sample rule as the event weight: on a sample the map
is not meant for (data, another group) it is 1.

Deriving a map from processed samples:

```bash
suep-run -c configs/configs_mds -o output                  # 1. fill as usual
suep-reweight output/ --hist jet/ht --num data_2024 --den qcd \
    -o configs/configs_mds/ht_map.yaml                     # 2. shape ratio data/MC
# 3. reference it in reweights.yaml (ht_dataMC above), then run again
```

---

## `derived_plots.yaml`

Computed at **plot time** from saved histograms -- no reprocessing.

| `type` | Reads | Draws |
|---|---|---|
| `efficiency` | `numerator`, `denominator` | ratio with Clopper-Pearson intervals; `spans: [{lo, hi, label}]` shades x ranges; 2D sources give a 2D map |
| `ratio` | `numerator`, `denominator` | plain ratio |
| `profile_x` / `profile_y` | `source` (2D) | mean of y per x bin (or x per y) |
| `projection_x` / `projection_y` | `source` (2D) | projection onto one axis |
| `sig_vs_bkg` | `signal`, `background` | signal samples from one histogram, background samples from another, unit-normalized (`normalize: false` keeps yields) |

Common keys: `label_x` (default: the source's axis title), `label_y`, `log_y`.

**Region-aware form** -- one entry for a list of variables:

```yaml
matchfrac_csc:
  type: efficiency
  region: csc
  numerator: matched              # cuts of that region
  denominator: all
  label_y: fraction of CSC clusters LLP-matched
  vars: [csc_cluster_size, csc_cluster_eta, csc_cluster_time]
```

expands to `csc/matchfrac_csc/csc_cluster_size` (numerator
`csc/matched/csc_cluster_size`, denominator `csc/all/csc_cluster_size`) and so
on. Single-source types take `cut:` instead; a cut left out means the region's
per-event histogram. The explicit form names the histograms itself:

```yaml
eff_trigger:
  type: efficiency
  numerator: hlt_csccluster_loose/evt_max_csc_cluster_size
  denominator: csc/evt_max_csc_cluster_size
```

---

## `overlay.yaml`

Rebuilds the CSC, DT and RPC rechits of every **simulated** sample of the set
before anything is derived from them (`src/suep_plot/overlay.py`): the
simulated rechits that look like the hard process are kept, and the rechits
of a certified ZeroBias event are added in place of the simulated pileup and
noise. Data samples are untouched, and so is every other collection.

```yaml
mc_clean:
  csc_tpeak: [-30, 40]   # ns: kept when -30 < Tpeak < 40
  rpc_bx: [0, 1]         # kept bunch crossings
  dr: 0.4                # max dR to a gen jet or a reachable gen muon
  genjet_pt: 10          # GeV: gen jets above this count
add_zerobias: true       # false: clean only, add nothing (configs_noise_cleaning)
zerobias:                # required with add_zerobias: true, an error otherwise
  pool: zerobias_2024    # the datasets.yaml entry the events are drawn from
  lumi_mask: lumimasks/Cert_Collisions2024_378981_386951_Golden.json
  data_clean: {dr: 0.4}  # or false
  event_filters:         # optional: flag branches a ZeroBias event must pass
  - Flag_goodVertices
  - Flag_eeBadScFilter   # ...
```

All keys are required except `event_filters`; an unknown key is an error.

**Cleaning (`mc_clean`).** A simulated rechit is kept when it is **in time**
(CSC `Tpeak` window, RPC `Bx`; DT rechits carry no time and pass) **and**
within `dr` of a `GenJet` above `genjet_pt` (plain dR to the jet axis) **or**
of a reachable gen muon. The gen muons are the status-1 muons of
`SUEPGenPart` (or `GenPart`) that can reach the chambers (|eta| < 2.5; pT > 3
GeV below |eta| 0.9, pT > 2.5 GeV up to 1.2, p > 2.5 GeV beyond), and their
phi is bent to each hit with the 3D helix model of the DY noise study
(`src/suep_plot/propagation.py`). The values above are the study's working
point (`Generation/DYNoiseStudy/analysis/plot_matching_performance.py`);
`configs/configs_noise_cleaning` reproduces its efficiency and purity on its
own premix_truth events (`python scripts/compare_cleaning.py <run_dir>`).

**Picking (`zerobias`).** Every simulated event gets one event of the `pool`
in a lumi section the `lumi_mask` certifies, and within a sample no ZeroBias
event is used twice. With `event_filters`, only the certified events that
also pass every listed flag branch are in the pool at all; a pool file
without one of the branches cannot be read and counts as empty. The flags
are recorded in `pool.json`, and a run whose plans were made with other
flags is refused. The pairs are fixed before anything runs, by
`suep-overlay-plan`, in the run directory's `overlay/` (see
[overlay.md](overlay.md#running-an-overlay-set) and
[design-notes.md](design-notes.md#the-zerobias-overlay-overlaypy-overlay_poolpy-propagationpy)
for how). The partners of one simulated file come from one to four
consecutive ZeroBias files, i.e. one to four runs
([overlay.md](overlay.md#properties-of-the-pairing)). Only a sample with more
events than the pool certifies would get repeated partners: such events have
`events.overlay.reused` and are counted in the cutflow as `overlay_zb_reused`.

**DataClean (`data_clean`).** With `{dr: ...}`, the ZeroBias rechits within
`dr` of that event's own `jet_sel_foriso` jets (plain dR) or `muon_sel_foriso`
muons (phi bent, as above) are dropped; the set must define both selections
(with `collection:`). The jet ID they read is computed by the `jet_id` step;
no JEC is rerun on the ZeroBias jets, so their pT is the stored NanoAOD one.

What the events then hold, per system (`cscRechits`, `dtRecHits`,
`rpcRecHits`):

| Collection | Content |
|---|---|
| `<collection>` | the merged rechits: the kept simulated ones, then the kept ZeroBias ones, each with `fromZeroBias`; what the clustering reads |
| `<collection>MC` | every simulated rechit as read, with the cleaning's decision `cleanKeep` |
| `<collection>ZB` | every rechit of the ZeroBias partner, with DataClean's decision `dataCleanKeep` (all True when off) |
| `overlay` | per event: the partner's `run`, `luminosityBlock`, `event`, and `reused` |

The simulated and ZeroBias rechits must carry the same fields; the signal
samples' truth fields (`llpIdx`, ...) are therefore refused for now. Not
overlaid: segments, the HLT MDS clusters and the trigger decisions, which stay
the simulated ones.

How to run an overlay set and check a run, with the results of those checks:
[overlay.md](overlay.md).

---

## Expression language

Expressions in histograms, variables, selections, corrections, reweights and
any `weight` are evaluated with these names in scope:

- `events` -- the coffea NanoEvents array (also `ev`)
- `ak` -- awkward, `np` -- numpy
- builtins `abs`, `len`, `min`, `max`

```python
events.Jet.pt                                  # jagged per-jet pt
ak.num(events.Muon)                            # muons per event
ak.sum(events.Jet.pt, axis=1)                  # scalar HT
abs(events.Jet.eta) < 2.4                      # object-level mask
ak.firsts(events.Jet.pt)                       # None-safe leading jet
events.Jet.nearest(events.Muon).delta_r(events.Jet)   # dR to nearest muon
```

Missing values (`ak.firsts` on an empty event, `nearest` with no partner) are
dropped while filling, with the weights kept aligned. To see which collections
and fields a sample has after `derive()`:

```bash
suep-config fields configs/configs_mds -s suep_mDark2_temp1 --grep cscCluster --ranges
```

## When something is wrong

Nothing fails quietly:

- **Config mistakes** stop the run before any file is opened, naming the file:
  invalid YAML, an unknown directive, an unknown variable / selection /
  reweight map (with the closest name suggested), an unknown key in a region,
  axis or catalog entry, a histogram without an expression or binning, a bad
  `columns.yaml`, a step without what it needs.
- **Expressions** are evaluated on the first events of every sample's first
  file before processing starts; any that fails stops the run with a list. A
  failure later, on some chunk, stops it too, naming the histogram or
  selection, the sample and the expression. A histogram that cannot fill on
  one of the set's samples (a branch that sample lacks) therefore belongs in a
  set without that sample.
- `suep-config check <set>` runs all of this without processing anything.
