#!/usr/bin/env python
"""Evaluate ML track finding against truth and compare with the APR / CPR helices of the ntuple.

All algorithms go through the same matching (gnnhelix.metrics): purity >= 0.5 and completeness >= 0.5
(configurable), candidates with fewer than --min-hits hits dropped for every algorithm. Writes
<out>/summary.json and PNG plots (efficiency vs p and cos(theta), residuals).

Example: evaluate.py "test_ntuples/*.root" --model run1/model.pt --out eval --thr 0.5 --merge-chi2 12 --target-refit-d0 150
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.graph import GraphConfig, sample_to_graph  # noqa: E402
from gnnhelix.io import TREE_PATH, iter_samples  # noqa: E402
from gnnhelix.metrics import Cand, Evaluator, MatchConfig, cands_from_ntuple, cands_from_tracking, format_table  # noqa: E402
from gnnhelix.models import collate, load_checkpoint  # noqa: E402
from gnnhelix.tracking import FitConfig, build_candidates, merge_candidates, refine_candidates  # noqa: E402
from gnnhelix.truth import TruthConfig  # noqa: E402


def ml_candidates(graph, el, nl, a, fcfg):
    """Edge scores -> components -> (optional fragment merging) -> split / fit."""
    min_h = a.min_frag if a.merge_chi2 else fcfg.min_hits
    cands = build_candidates(graph.edge_index, el, graph.n_nodes, thr=a.thr, min_hits=min_h,
                             node_score=nl, node_thr=a.node_thr)
    if a.merge_chi2:
        return cands_from_tracking(merge_candidates(graph.raw, cands, fcfg, a.merge_chi2, a.merge_chi2))
    return cands_from_tracking(refine_candidates(graph.raw, cands, fcfg))


def make_plots(ev: Evaluator, summ, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"ml": "C3", "apr": "C0", "cpr": "C2"}
    for var, lab in (("vs_p", "p [MeV/c]"), ("vs_cos", "cos(theta) = pz/p")):
        cats = [c for c in ("target_e-", "target_e+", "cosmic_mu_down", "cosmic_mu_up")
                if any(c in summ[al]["categories"] for al in summ)]
        fig, axs = plt.subplots(1, max(len(cats), 1), figsize=(4.2 * max(len(cats), 1), 3.6), squeeze=False)
        for ax, c in zip(axs[0], cats):
            for al, d in summ.items():
                e = d["categories"].get(c)
                if not e:
                    continue
                b = e[var]
                ed = np.array(b["edges"]); x = 0.5 * (ed[1:] + ed[:-1])
                y = np.array([np.nan if v is None else v for v in b["eff"]])
                er = np.array([np.nan if v is None else v for v in b["err"]])
                ax.errorbar(x, y, er, xerr=0.5 * np.diff(ed), fmt="o", ms=3, color=cols.get(al), label=al)
            ax.set_title(c); ax.set_xlabel(lab); ax.set_ylabel("efficiency"); ax.set_ylim(0, 1.05); ax.grid(alpha=.3)
        axs[0][0].legend()
        fig.tight_layout(); fig.savefig(os.path.join(outdir, f"eff_{var}.png"), dpi=110); plt.close(fig)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
    rng = {"dp": (-0.2, 0.2), "dR": (-0.2, 0.2), "dlam": (-100, 100), "dd0": (-60, 60)}
    names = {"dp": "dp/p", "dR": "dR/R", "dlam": "dlambda [mm/rad]", "dd0": "dd0 [mm]"}
    for ax, k in zip(axs, ("dp", "dR", "dlam", "dd0")):
        for al in ev.algos:
            v = [r[k] for r in ev.resid[al] if r["cat"].startswith("target_")]
            if v:
                ax.hist(np.clip(v, *rng[k]), bins=50, range=rng[k], histtype="step", color=cols.get(al), label=al)
        ax.set_xlabel(names[k]); ax.set_title("target e+- residuals")
    axs[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(outdir, "residuals.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None, help="checkpoint from train.py (omit: APR/CPR only)")
    ap.add_argument("--thr", type=float, default=0.5, help="edge score threshold")
    ap.add_argument("--node-thr", type=float, default=None, help="optional node score threshold")
    ap.add_argument("--min-hits", type=int, default=6, help="min hits of any candidate (all algorithms)")
    ap.add_argument("--purity", type=float, default=0.5)
    ap.add_argument("--completeness", type=float, default=0.5)
    ap.add_argument("--target-sigma", type=float, default=None, help="target pseudo-point sigma [mm] in the circle fit")
    ap.add_argument("--split-chi2", type=float, default=None, help="split candidates with circle chi2/ndf above this")
    ap.add_argument("--merge-chi2", type=float, default=12.0,
                    help="merge fragments (needed for short edge range): joint chi2/ndf cut (default 12; 0: no merging)")
    ap.add_argument("--target-refit-d0", type=float, default=None,
                    help="refit through the target if |d0| above this [mm] (FitConfig.target_refit_d0)")
    ap.add_argument("--min-frag", type=int, default=3, help="min hits of a fragment before merging")
    ap.add_argument("--tree", default=TREE_PATH, help="ntuple TTree path (old study ntuples: hml/events)")
    ap.add_argument("--extra-dt", type=float, default=None)
    ap.add_argument("--max-events", type=int, default=None)
    ap.add_argument("--truth-min-hits", type=int, default=10)
    ap.add_argument("--truth-min-p", type=float, default=40.0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(max(a.threads, 1))
    os.makedirs(a.out, exist_ok=True)
    tcfg = TruthConfig(min_hits=a.truth_min_hits, min_p=a.truth_min_p)
    fcfg = FitConfig(min_hits=a.min_hits, target_sigma=a.target_sigma, split_chi2=a.split_chi2,
                     target_refit_d0=a.target_refit_d0)
    mcfg = MatchConfig(purity=a.purity, completeness=a.completeness, min_hits=a.min_hits)
    model, gcfg = None, GraphConfig()
    if a.model:
        model, gd, _ = load_checkpoint(a.model)
        gcfg = GraphConfig(**gd)
    algos = (["ml"] if model else []) + ["apr", "cpr"]
    ev = Evaluator(algos, mcfg)
    ye, pe, yn, pn = [], [], [], []
    buf = []

    def flush():
        if not buf:
            return
        if model is not None:
            with torch.no_grad():
                b = collate([g.to_dict() for _, g, _ in buf])
                el, nl = model(b["x"], b["edge_index"], b["edge_attr"])
                el = None if el is None else torch.sigmoid(el).numpy()
                nl = torch.sigmoid(nl).numpy()
            eo = no = 0
        for (s, g, tr) in buf:
            cands = {}
            if model is not None:
                e_s = None if el is None else el[eo:eo + g.n_edges]
                n_s = nl[no:no + g.n_nodes]
                eo += g.n_edges; no += g.n_nodes
                if g.y_edge is not None:
                    pn.append(n_s); yn.append(g.y_node)
                    if e_s is not None:
                        pe.append(e_s); ye.append(g.y_edge)
                cands["ml"] = ml_candidates(g, e_s, n_s, a, fcfg)
            cands["apr"] = cands_from_ntuple(s, "apr", mcfg.bz)
            cands["cpr"] = cands_from_ntuple(s, "cpr", mcfg.bz)
            ev.add(s, tr, cands)
        buf.clear()

    t0 = time.time(); n = 0
    for s in iter_samples(a.inputs, tree=a.tree, extra_dt=a.extra_dt, max_events=a.max_events):
        g, tr = sample_to_graph(s, gcfg, tcfg)
        buf.append((s, g, tr)); n += 1
        if len(buf) >= 64:
            flush()
    flush()
    summ = ev.summary()
    extra = {}
    if ye:
        from sklearn.metrics import roc_auc_score
        extra["edge_auc"] = float(roc_auc_score(np.concatenate(ye), np.concatenate(pe)))
    if yn:
        from sklearn.metrics import roc_auc_score
        extra["node_auc"] = float(roc_auc_score(np.concatenate(yn), np.concatenate(pn)))
    out = dict(summary=summ, extra=extra, n_tc=n, args=vars(a))
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"{n} time clusters in {time.time()-t0:.1f}s; {extra}")
    print(format_table(summ, ("target_e-", "target_e+", "cosmic_mu_down", "cosmic_mu_up", "all_target")))
    for al, d in summ.items():
        r = d["residuals"].get("all_target")
        if r:
            print(f"{al:4s} target residuals: " + ", ".join(
                f"{k}: mean {v['mean']:+.3g} sigma68 {v['sigma68']:.3g}" for k, v in r.items() if v["n"]))
    make_plots(ev, summ, a.out)


if __name__ == "__main__":
    main()
