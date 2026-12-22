#!/usr/bin/env python
"""Train the Interaction Network on cached graphs (see build_dataset.py).

Inputs are one or more directories of shards (<name>.pt + dataset.json, all built with the same graph
configuration). Shards are taken per directory in the order given, sorted by name within a directory.
The train / validation split is by shard (= input ntuple file): --val-regex / --val-files select the
validation shards, --val-frac takes the last fraction; --exclude-regex drops shards (e.g. a held-out
test set) from both. Writes <out>/model.pt (best validation edge AUC), <out>/config.json, <out>/log.json.

Examples:
  train.py graphs/ --out run1 --hidden 32 --n-iter 4 --epochs 15
  train.py graphs_nominal/ graphs_reduced/ --out run2 --config configs/deployed_h32i4.yaml
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.config import parse_with_config  # noqa: E402
from gnnhelix.graph import edge_feature_names, node_feature_names  # noqa: E402
from gnnhelix.models import build_model, collate, save_checkpoint  # noqa: E402


def bce(logit, y, pos_weight, sw=None):
    """Class-weighted BCE (positives weighted by pos_weight). ``sw``: optional per-item weights
    (short-track up-weighting), normalised by their sum within the batch."""
    if logit.numel() == 0:
        return logit.sum()
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    w = y * pos_weight + (1 - y)
    if sw is not None:
        w = w * sw
        return (w * ce).sum() / sw.sum()
    return (w * ce).mean()


def short_weights(b, W, nmax):
    """Per-edge and per-node weights: W for items of a trackable particle with <= nmax TC hits.
    A true edge takes its particle's hit count; a false edge counts as short if either end hit
    belongs to a short particle. Returns (None, None) when W == 1 or the graphs lack 'pnh'."""
    if W == 1.0 or "pnh" not in b:
        return None, None
    p = b["pnh"]
    short_n = (p > 0) & (p <= nmax)
    pa, pb = p[b["edge_index"][0]], p[b["edge_index"][1]]
    sa, sb = (pa > 0) & (pa <= nmax), (pb > 0) & (pb <= nmax)
    short_e = torch.where(b["y_edge"] > 0, sa & sb, sa | sb)
    one = torch.ones_like(p)
    return one[b["edge_index"][0]] * (1 + (W - 1) * short_e.float()), one * (1 + (W - 1) * short_n.float())


def batches(graphs, bs, shuffle, rng):
    idx = np.arange(len(graphs))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield collate([graphs[j] for j in idx[i:i + bs]])


def evaluate(model, graphs, bs, pw_e, pw_n):
    model.eval()
    le, ln, ye, pe, yn, pn = [], [], [], [], [], []
    with torch.no_grad():
        for b in batches(graphs, bs, False, None):
            el, nl = model(b["x"], b["edge_index"], b["edge_attr"])
            le.append(bce(el, b["y_edge"], pw_e).item() * len(el))
            ye.append(b["y_edge"].numpy()); pe.append(torch.sigmoid(el).numpy())
            ln.append(bce(nl, b["y_node"], pw_n).item() * len(nl))
            yn.append(b["y_node"].numpy()); pn.append(torch.sigmoid(nl).numpy())
    ye, pe, yn, pn = (np.concatenate(v) for v in (ye, pe, yn, pn))
    pred = pe > 0.5
    return dict(
        node_auc=float(roc_auc_score(yn, pn)) if 0 < yn.sum() < len(yn) else float("nan"),
        node_loss=sum(ln) / len(yn),
        edge_auc=float(roc_auc_score(ye, pe)) if 0 < ye.sum() < len(ye) else float("nan"),
        edge_loss=sum(le) / len(ye),
        edge_prec=float((pred & (ye > 0)).sum() / max(pred.sum(), 1)),
        edge_rec=float((pred & (ye > 0)).sum() / max((ye > 0).sum(), 1)))


def select_shards(dirs, a):
    """Return (train shard paths, validation shard paths)."""
    shards = []
    for d in dirs:
        found = sorted(glob.glob(os.path.join(d, "*.pt")), key=os.path.basename)
        if not found:
            sys.exit(f"no .pt shards in {d}")
        shards += found
    if a.exclude_regex:
        shards = [s for s in shards if not re.search(a.exclude_regex, os.path.basename(s))]
    if len(shards) < 2:
        sys.exit("need at least 2 shards (train/val split is by file)")
    if a.val_files:
        val = [s for s in shards if os.path.basename(s) in a.val_files]
    elif a.val_regex:
        val = [s for s in shards if re.search(a.val_regex, os.path.basename(s))]
    else:
        val = shards[-max(1, int(round(a.val_frac * len(shards)))):]
    if not val or len(val) == len(shards):
        sys.exit("validation selection is empty or covers every shard")
    return [s for s in shards if s not in val], val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="directories with shards (.pt) and dataset.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--n-iter", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32, help="graphs per batch")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--node-weight", type=float, default=0.5, help="weight of the auxiliary node loss")
    ap.add_argument("--val-frac", type=float, default=0.25, help="fraction of shards used for validation")
    ap.add_argument("--val-regex", default=None, help="regex on the shard file name selecting validation shards")
    ap.add_argument("--val-files", nargs="*", default=None, help="explicit validation shard names")
    ap.add_argument("--exclude-regex", default=None, help="regex on the shard file name: drop these shards "
                    "(held-out test set)")
    ap.add_argument("--max-graphs", type=int, default=None, help="cap on training graphs")
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--short-weight", type=float, default=1.0,
                    help="loss weight of edges/nodes of trackable particles with <= --short-max-hits TC hits "
                         "(needs graphs with 'pnh'; 1: off)")
    ap.add_argument("--short-max-hits", type=int, default=13)
    ap.add_argument("--seed", type=int, default=1)
    a = parse_with_config(ap, "train")
    torch.set_num_threads(max(a.threads, 1))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    tr_s, val_s = select_shards(a.data, a)
    load = lambda lst: [g for s in lst for g in torch.load(s, weights_only=False)]
    tr, va = load(tr_s), load(val_s)
    if a.max_graphs:
        tr = tr[:a.max_graphs]
    print(f"train {len(tr)} graphs ({len(tr_s)} files), val {len(va)} graphs ({len(val_s)} files)")
    ye = np.concatenate([g["y_edge"] for g in tr]); yn = np.concatenate([g["y_node"] for g in tr])
    pw_e = float((1 - ye.mean()) / max(ye.mean(), 1e-6)); pw_n = float((1 - yn.mean()) / max(yn.mean(), 1e-6))
    print(f"edge pos frac {ye.mean():.3f} (pos_weight {pw_e:.2f}), node pos frac {yn.mean():.3f} (pos_weight {pw_n:.2f})")
    ds = [json.load(open(os.path.join(d, "dataset.json"))) for d in a.data]
    if any(d["graph"] != ds[0]["graph"] for d in ds):
        sys.exit("the input directories were built with different graph configurations")
    ds = ds[0]
    if a.short_weight != 1.0 and "pnh" not in tr[0]:
        print("WARNING: graphs have no 'pnh': --short-weight ignored (unit weights)")
    model = build_model(dict(kind="in", n_node=len(node_feature_names(ds["graph"])),
                             n_edge=len(edge_feature_names(ds["graph"])),
                             hidden=a.hidden, n_iter=a.n_iter))
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.05)
    best, log = -1, []
    for ep in range(a.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in batches(tr, a.batch_size, True, rng):
            el, nl = model(b["x"], b["edge_index"], b["edge_attr"])
            we, wn = short_weights(b, a.short_weight, a.short_max_hits)
            loss = bce(el, b["y_edge"], pw_e, we) + a.node_weight * bce(nl, b["y_node"], pw_n, wn)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tot += loss.item(); nb += 1
        sched.step()
        m = evaluate(model, va, 64, pw_e, pw_n)
        m.update(epoch=ep + 1, train_loss=tot / nb, time=time.time() - t0)
        log.append(m)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()), flush=True)
        if m["edge_auc"] > best:
            best = m["edge_auc"]
            save_checkpoint(os.path.join(a.out, "model.pt"), model, ds["graph"], extra=dict(epoch=ep + 1, metrics=m))
    json.dump(dict(args=vars(a), graph=ds["graph"], model=model.cfg, best=best, log=log, train_files=tr_s,
                   val_files=val_s), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    print(f"best val edge_auc = {best:.4f}")


if __name__ == "__main__":
    main()
