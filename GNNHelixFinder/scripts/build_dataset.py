#!/usr/bin/env python
"""Convert GNNHelixDump ntuples into cached per-time-cluster graphs (one torch shard per input file).

Each shard <out>/<ntuple stem>.pt is a list of dicts (numpy arrays: x, edge_index, edge_attr, raw,
y_node, y_edge, pid, plus meta). <out>/dataset.json records the configuration and graph statistics.
Splitting train/validation is done by shard (= input file) in train.py. Run once per output directory
(dataset.json describes the whole directory).

Example: build_dataset.py "ntuples/gnnhelix_*.root" --out graphs/ --config configs/deployed_h32i4.yaml
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.config import parse_with_config  # noqa: E402
from gnnhelix.graph import GraphConfig, graph_stats, sample_to_graph  # noqa: E402
from gnnhelix.io import TREE_PATH, expand_files, iter_samples  # noqa: E402
from gnnhelix.truth import TruthConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="ntuple files / globs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tree", default=TREE_PATH, help="ntuple TTree path (old study ntuples: hml/events)")
    ap.add_argument("--max-events", type=int, default=None, help="per file")
    ap.add_argument("--extra-dt", type=float, default=None, help="also include non-TC hits within +-dt ns of t0")
    ap.add_argument("--min-hits", type=int, default=4, help="skip TCs with fewer hits")
    ap.add_argument("--keep-empty", type=float, default=1.0,
                    help="fraction of TCs without any trackable particle to keep (downsampling)")
    ap.add_argument("--max-dplane", type=int, default=6)
    ap.add_argument("--tau", type=float, default=30.0, help="|dt| edge cut [ns]")
    ap.add_argument("--phimax", type=float, default=1.2, help="|dphi| edge cut [rad]")
    ap.add_argument("--bkg-bit", type=int, default=6, help="h_flag bit used as bkg feature (-1: off)")
    ap.add_argument("--feature-set", default="v1", choices=["v1", "v2"],
                    help="v1: node/edge features of the deployed model (the only set the C++ finder implements); "
                         "v2: extended experimental set (see graph.py NODE_FEATURES_V2)")
    ap.add_argument("--truth-min-hits", type=int, default=10)
    ap.add_argument("--truth-min-p", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=1)
    a = parse_with_config(ap, "graph")
    os.makedirs(a.out, exist_ok=True)
    gcfg = GraphConfig(max_dplane=a.max_dplane, tau=a.tau, phimax=a.phimax, bkg_bit=a.bkg_bit,
                       feature_set=a.feature_set)
    tcfg = TruthConfig(min_hits=a.truth_min_hits, min_p=a.truth_min_p)
    rng = np.random.default_rng(a.seed)
    allg = []
    for fn in expand_files(a.inputs):
        t0 = time.time()
        shard = []
        for s in iter_samples(fn, tree=a.tree, extra_dt=a.extra_dt, min_hits=a.min_hits, max_events=a.max_events):
            g, tr = sample_to_graph(s, gcfg, tcfg)
            if not tr.trackable.any() and rng.random() > a.keep_empty:
                continue
            d = g.to_dict()
            d["meta"] = np.array([s.run, s.subrun, s.event, s.tc], np.int64)
            shard.append(d)
            allg.append(g)
        stem = os.path.splitext(os.path.basename(fn))[0]
        torch.save(shard, os.path.join(a.out, stem + ".pt"))
        print(f"{fn}: {len(shard)} graphs in {time.time()-t0:.1f}s")
    st = graph_stats(allg)
    print(json.dumps(st, indent=1))
    json.dump(dict(graph=gcfg.to_dict(), truth=tcfg.__dict__, stats=st, args=vars(a)),
              open(os.path.join(a.out, "dataset.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
