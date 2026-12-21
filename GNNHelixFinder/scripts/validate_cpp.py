#!/usr/bin/env python
"""Compare the C++ GNNHelixFinder (debug tree, fcl option debugTree) with the python pipeline.

Needs the output of an art job that ran GNNHelixFinder with debugTree enabled on the same events as
the GNNHelixDump ntuple. For every time cluster of the debug tree (tree <module label>/mlfinder) the
python graph (gnnhelix.graph), torch scores (gnnhelix.models) and candidates / fits
(gnnhelix.tracking: the evaluate.py path with --thr/--merge-chi2 of the exported weights file) are
rebuilt from the GNNHelixDump ntuple of the same dig file and compared:
  * node features (identical hit sets / order), edge lists and edge features,
  * edge / node scores (max |delta|),
  * final candidate hit sets (exact set match) and helix parameters (R, xc, yc, lambda).

Example: validate_cpp.py --cpp cpp_job.root --tree <label>/mlfinder --ntuple dump.root --model model.pt --out report.json
         (add --refit-d0 150 when the C++ job ran with targetRefitD0 : 150)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import uproot

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.graph import GraphConfig, build_graph  # noqa: E402
from gnnhelix.io import TREE_PATH, iter_samples  # noqa: E402
from gnnhelix.models import load_checkpoint  # noqa: E402
from gnnhelix.tracking import FitConfig, build_candidates, merge_candidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--ntuple", required=True)
    ap.add_argument("--ntuple-tree", default=TREE_PATH, help="TTree path of the dump ntuple (old study ntuples: hml/events)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tree", required=True, help="debug tree of the C++ job: <GNNHelixFinder module label>/mlfinder")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--merge-chi2", type=float, default=12.0)
    ap.add_argument("--min-hits", type=int, default=6)
    ap.add_argument("--min-frag", type=int, default=3)
    ap.add_argument("--refit-d0", type=float, default=None)
    ap.add_argument("--refit-sigma", type=float, default=30.0)
    ap.add_argument("--refit-chi2", type=float, default=3.0)
    ap.add_argument("--max-events", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    model, gd, _ = load_checkpoint(a.model)
    gcfg = GraphConfig(**gd)
    fcfg = FitConfig(min_hits=a.min_hits, target_refit_d0=a.refit_d0, target_refit_sigma=a.refit_sigma,
                     target_refit_chi2=a.refit_chi2)
    t = uproot.open(a.cpp)[a.tree]
    C = t.arrays(library="np")
    ncpp = len(C["d_event"])
    key = {(int(C["d_run"][k]), int(C["d_subrun"][k]), int(C["d_event"][k]), int(C["d_tc"][k])): k for k in range(ncpp)}
    R = dict(n_cpp_tc=ncpp, n_compared=0, n_missing_py=0, n_hitset_diff=0, n_graph_same=0, max_dnode=0., max_dedge_feat=0.,
             max_dscore_edge=0., max_dscore_node=0., n_cand_py=0, n_cand_cpp=0, n_cand_exact=0, n_tc_cand_same=0,
             n_py_nofit=0, n_par_cmp=0, max_rel_dR=0., max_dxc=0., max_dlam_rel=0., n_par_bad=0, diffs=[])
    seen = set()
    for s in iter_samples(a.ntuple, tree=a.ntuple_tree, max_events=a.max_events):
        k = key.get((s.run, s.subrun, s.event, s.tc))
        if k is None:
            continue
        seen.add(k)
        hit_cpp = np.asarray(C["d_hit"][k])
        if len(hit_cpp) != s.nhits or not np.array_equal(hit_cpp, s.hit_index):
            R["n_hitset_diff"] += 1
            R["diffs"].append(dict(ev=int(s.event), tc=s.tc, why="hit set", n_cpp=len(hit_cpp), n_py=s.nhits))
            continue
        R["n_compared"] += 1
        g = build_graph(s.hits, s.t0, gcfg)
        n = g.n_nodes
        xc_ = np.asarray(C["d_x"][k]).reshape(n, -1)
        R["max_dnode"] = max(R["max_dnode"], float(np.abs(xc_ - g.x).max()) if n else 0.)
        ei = np.stack([np.asarray(C["d_ei"][k]), np.asarray(C["d_ej"][k])]).astype(np.int64)
        ea = np.asarray(C["d_ea"][k]).reshape(-1, 7)
        if ei.shape != g.edge_index.shape or not np.array_equal(ei, g.edge_index):
            R["diffs"].append(dict(ev=int(s.event), tc=s.tc, why="edge list", n_cpp=ei.shape[1], n_py=g.n_edges))
            continue
        R["n_graph_same"] += 1
        if g.n_edges:
            R["max_dedge_feat"] = max(R["max_dedge_feat"], float(np.abs(ea - g.edge_attr).max()))
        with torch.no_grad():
            el, nl = model(torch.from_numpy(g.x), torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_attr))
            es, ns = torch.sigmoid(el).numpy(), torch.sigmoid(nl).numpy()
        es_c, ns_c = np.asarray(C["d_es"][k]), np.asarray(C["d_ns"][k])
        if g.n_edges:
            R["max_dscore_edge"] = max(R["max_dscore_edge"], float(np.abs(es_c - es).max()))
        if n >= 2:
            R["max_dscore_node"] = max(R["max_dscore_node"], float(np.abs(ns_c - ns).max()))
        # candidates (evaluate.py path: build_candidates -> merge_candidates)
        py = []
        if n >= 2:
            cands = build_candidates(g.edge_index, es, n, thr=a.thr, min_hits=a.min_frag)
            py = merge_candidates(g.raw, cands, fcfg, a.merge_chi2, a.merge_chi2)
        coff = np.asarray(C["d_coff"][k]); cn = np.asarray(C["d_cnode"][k])
        cpp = [frozenset(cn[coff[i]:coff[i + 1]].tolist()) for i in range(len(coff) - 1)]
        R["n_cand_py"] += len(py); R["n_cand_cpp"] += len(cpp)
        pyset = [frozenset(c.nodes.tolist()) for c in py]
        same_tc = sorted(map(sorted, pyset)) == sorted(map(sorted, cpp))
        R["n_tc_cand_same"] += int(same_tc)
        for i, ps in enumerate(pyset):
            if py[i].fit is None:
                R["n_py_nofit"] += 1
            if ps in cpp:
                R["n_cand_exact"] += 1
                j = cpp.index(ps)
                f = py[i].fit
                if f is not None and int(C["d_hasfit"][k][j]):
                    R["n_par_cmp"] += 1
                    dR = abs(C["d_R"][k][j] - f["R"]) / f["R"]
                    dxc = max(abs(C["d_xc"][k][j] - f["xc"]), abs(C["d_yc"][k][j] - f["yc"]))
                    dl = abs(C["d_lam"][k][j] - f["lam"]) / abs(f["lam"])
                    R["max_rel_dR"] = max(R["max_rel_dR"], float(dR)); R["max_dxc"] = max(R["max_dxc"], float(dxc))
                    R["max_dlam_rel"] = max(R["max_dlam_rel"], float(dl))
                    if dR > 1e-3 or dl > 1e-3:
                        R["n_par_bad"] += 1
                        R["diffs"].append(dict(ev=int(s.event), tc=s.tc, why="params", dR=float(dR), dlam=float(dl)))
        if not same_tc:
            R["diffs"].append(dict(ev=int(s.event), tc=s.tc, why="candidates", nodes=n, py=[sorted(x) for x in pyset],
                                   cpp=[sorted(x) for x in cpp]))
    R["n_cpp_tc_not_in_ntuple"] = ncpp - len(seen)
    R["diffs"] = R["diffs"][:30]
    print(json.dumps({k: v for k, v in R.items() if k != "diffs"}, indent=1))
    print("first differences:", json.dumps(R["diffs"][:8])[:3000])
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
