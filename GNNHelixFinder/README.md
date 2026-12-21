# GNNHelixFinder

## Introduction

Training, evaluation and weight export for a graph-neural-network helix finder that runs on the
time clusters of the trigger (`TrigTZClusterFinder`) and replaces the APR helix finder
(`AgnosticHelixFinder`) in the trigger chain. For every time cluster a graph is built (nodes = combo
hits, edges = hit pairs close in plane / time / azimuth). An Interaction Network classifies the edges
(and, with an auxiliary head, the nodes); connected components of the edges above threshold are
merged and fitted (circle + phi-z line) into helix seeds. The inference and the seed fit run in C++ in
the `GNNHelixFinder` art module (`Mu2e/Offline:Offline/TrkPatRec/`, plus its weight file in
`Offline/TrkPatRec/data/`); **this directory is training only** and is not needed to run the module.

Deployed recipe: **`in_h32_i4_dp6sw_mix`** -- Interaction Network, hidden 32, 4 message-passing
iterations (41,122 parameters), edges up to 6 planes apart, short-track loss weighting, trained on the
union of the graph sets of two tracker conditions (nominal tracker and reduced tracker). Everything
that defines it is in [`configs/dp6sw_mix.yaml`](configs/dp6sw_mix.yaml).

Expected performance of the deployed model (python, merge chi2/ndf 12, target refit for |d0| > 150 mm,
edge threshold 0.5, >= 6 hits; held-out test files, MC with pileup; efficiency = candidate with
>= 50% purity and >= 50% completeness for a trackable particle in a time cluster):

| test sample | target e- / e+ eff. [%] | fake cand. / TC | cosmic mu down / up eff. [%] @ fakes/TC | edge AUC |
|---|---|---|---|---|
| nominal tracker | 99.0 / 98.7 | 0.070 | 97.9 / 96.6 @ 0.099 | 0.977 |
| reduced tracker | 94.4 / 95.4 | 0.106 | 94.8 / 93.3 @ 0.126 | 0.953 |

(for comparison, APR on the same events: 89.7 / 91.4 and 92.6 / 93.8 for e-/e+ with 0.015 and 0.236
fakes/TC). The validation edge AUC at the end of training is 0.953 (precision 0.91, recall 0.90 at 0.5).

## Data flow

```
dig files --[art: GNNHelixDump (ArtAnalysis)]--> ntuple, TTree gnnhelix/events (1 entry / event)
ntuple --scripts/build_dataset.py--> graph shards (*.pt + dataset.json)
shards --scripts/train.py--> model.pt (+ config.json, log.json)
model.pt --scripts/evaluate.py--> efficiency / fakes / residuals vs truth, APR and CPR
model.pt --scripts/export_weights.py--> plain-text weight file
   -> install as Offline/TrkPatRec/data/<name>.txt (read by GNNHelixFinder; no torch on the C++ side)
scripts/validate_cpp.py: compare the C++ module with python (graphs, scores, candidates, fits)
```

The dump job reruns the trigger reconstruction on digis (time clusters, APR and CPR helix finders)
and writes, per event, the combo hits, time clusters, MC truth particles and the APR / CPR helices.
The ntuple schema is read in `src/gnnhelix/io.py` (branches `h_*`, `tc_*`, `mc_*`, `ah_*`, `ch_*`,
plus the event scalars) and is produced by the `GNNHelixDump` module in `Mu2e/ArtAnalysis`. Ntuples
written by the early study versions of the dump (tree `hml/events`) are read with `--tree hml/events`.

## Environment

```
source GNNHelixFinder/setup_env.sh      # pyenv ana 2.7.0: torch 2.5, uproot, awkward, sklearn, matplotlib, PyYAML
```
No other packages are needed (no torch_geometric, no ONNX). CPU only; the graphs are small. Use
`--threads` of `train.py` (default 4) to set the torch threads.

## Quick test

```
cd GNNHelixFinder && python -m unittest discover -s tests
```
Generates toy ntuples (`scripts/make_toy.py`, exact ntuple schema), builds graphs, trains one epoch,
exports and re-reads the weight file, runs `evaluate.py` (CPU, ~30 s).

## Retraining the deployed model

Inputs: ntuples of flat-momentum e-, flat e+ and cosmic samples with pileup (digis
`dig.mu2e.{FlateMinus,FlatePlus,CosmicSignal}Mix1BB.MDC2025be_best_v1_5.art` for the nominal tracker,
the same with `..._v2_0` for the reduced tracker; ~40 / 40 / 20 ntuple files each), dumped with
`GNNHelixDump`. The train / validation / test split is by ntuple file: for the flat samples files
0035-0039 are test, 0030-0034 validation, the rest training; for cosmics 0018-0019 test, 0015-0017
validation (adapt the regexes in the config to your file names).

```
# 1. graphs, one directory per tracker condition (all samples of a condition in the same directory)
python scripts/build_dataset.py "ntuples_nominal/*.root" --out graphs_nominal --config configs/dp6sw_mix.yaml
python scripts/build_dataset.py "ntuples_reduced/*.root" --out graphs_reduced --config configs/dp6sw_mix.yaml

# 2. training: 30 epochs, ~100 min on 4 CPUs (6.5 min / epoch, ~150 training shards)
python scripts/train.py graphs_nominal graphs_reduced --out model --config configs/dp6sw_mix.yaml

# 3. evaluation on the test files (python reference of the whole chain)
python scripts/evaluate.py "ntuples_nominal/*[test files].root" --model model/model.pt --out eval \
       --merge-chi2 12 --target-refit-d0 150

# 4. export, then install as Offline/TrkPatRec/data/<name>.txt
python scripts/export_weights.py model/model.pt --out in_h32_i4_dp6sw_mix.txt --config configs/dp6sw_mix.yaml
```

Notes on the recipe:
* The graph options (`max_dplane 6`, `tau 30`, `phimax 1.2`, `bkg_bit 6`, `feature_set v1`) are written
  into the weight file; the C++ module builds its graph from them. `build_dataset.py` defaults are the
  deployed values.
* `--short-weight 3 --short-max-hits 13` multiplies the loss of edges / nodes of trackable particles with
  at most 13 hits in the time cluster by 3 (needs the `pnh` array that `build_dataset.py` stores).
* Edge and node losses are class-weighted BCE (positive weight from the training sample), node loss
  weight 0.5, Adam lr 2e-3 with cosine decay to 5%, gradient clipping 5, batch size 256 graphs, seed 1.
  The checkpoint with the best validation edge AUC is kept.
* The held-out test shards must never be in the training directories: use `--exclude-regex` (as in the
  config) if the graph directories contain them.
* `export_weights.py` is deterministic: re-exporting the same checkpoint reproduces the committed weight
  file byte for byte. The `tracking` thresholds it writes are the defaults of the C++ module.

## Graph definition (what the C++ module must reproduce)

See `src/gnnhelix/graph.py`. Nodes: combo hits with 14 features (`x y z r cosphi sinphi dt edep nsh ures
vres ux uy bkg`, scaled by the constants of `GraphConfig`). Edges: pairs with `0 < |dplane| <= max_dplane`
(or the same plane, other face), `|dt| < tau`, `|dphi| < phimax`, oriented from lower to higher
(plane, face), with 7 features (`dz dphi dr dt dphi_dz kappa dphic_dz`). Edge order is the order of
`np.triu_indices` after filtering. `feature_set v2` (extra experimental features) exists in the python code
but is **not** implemented by the C++ module: only `v1` models can be deployed.

## Weight file format (`HELIXML_IN 1`)

Plain text, one record per line (see `scripts/export_weights.py`): the first line `HELIXML_IN 1` is only
the format identifier (kept for compatibility with the C++ reader and existing weight files), followed by
`model`, `graph`, `node_features`, `edge_features`, `tracking` records and one `tensor <name> <ndim>
<dims>` record per parameter with the float32 values (9 significant digits, row-major).

## Keeping the python and the C++ in sync

Any change of the following in this directory needs the matching change in
`Offline/TrkPatRec/src/GNNHelixFinder_module.cc` (and its weight reader), and a new weight file:
* node / edge feature definitions and order, scale constants, edge selection and ordering (`graph.py`);
* the network architecture and parameter names (`models.py`): the exported tensor names are the
  `state_dict` keys;
* candidate building, fragment merging, circle and phi-z fits (`tracking.py`: union-find on edges above
  threshold, `merge_candidates`, `FitConfig`), including the `tracking` thresholds of the weight file;
* the weight file layout (`export_weights.py`).
`scripts/validate_cpp.py` checks the C++ against the python on the same events: it needs the output of an
art job that ran `GNNHelixFinder` with its debug tree enabled (tree `<module label>/mlfinder`) and the
`GNNHelixDump` ntuple of the same input file, and reports graph identity, score differences (expected
<~ 2e-6), exact candidate hit sets and fit-parameter differences (expected dR/R < 1e-3). It reads the
debug-tree branch names (`d_*`) written by the module.

## Layout

```
GNNHelixFinder/
  README.md  setup_env.sh
  configs/dp6sw_mix.yaml     deployed recipe (graph / train / export sections = option defaults)
  scripts/                   build_dataset.py train.py evaluate.py export_weights.py validate_cpp.py make_toy.py
  src/gnnhelix/              io graph truth models tracking metrics config toy
  tests/                     toy end-to-end test
```
