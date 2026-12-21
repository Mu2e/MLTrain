#!/usr/bin/env python
"""Export a train.py checkpoint (InteractionNetwork) to the plain-text weights file read by the
C++ GNNHelixFinder module (Offline/TrkPatRec). No torch / ONNX dependency on the C++ side.

File layout (whitespace separated, one record per line, '#' comment lines allowed):
  HELIXML_IN <format version>
  model   <key> <value> ...          (kind n_node n_edge hidden n_iter layers layernorm)
  graph   <key> <value> ...          (GraphConfig: edge cuts + normalisation constants)
  node_features <name> ...           (feature order, checked by the C++ code)
  edge_features <name> ...
  tracking <key> <value> ...         (thresholds of the validated evaluate.py run)
  tensor <name> <ndim> <dims...>     followed by the float32 values (row-major) on the next line(s)
Values are written with 9 significant digits (exact float32 round trip).

The thresholds under "tracking" are the values the C++ module uses by default; they should be the ones
validated with evaluate.py. The graph and feature definitions of the file are those of the checkpoint.

Example:
  export_weights.py run1/model.pt --out GNNHelixFinder_h32i4.weights.txt --config configs/deployed_h32i4.yaml
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.config import parse_with_config  # noqa: E402
from gnnhelix.graph import edge_feature_names, node_feature_names  # noqa: E402
from gnnhelix.models import load_checkpoint  # noqa: E402
from gnnhelix.tracking import FitConfig  # noqa: E402

FORMAT = 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="checkpoint (model.pt) from train.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.5, help="edge score threshold")
    ap.add_argument("--node-thr", type=float, default=None, help="optional node score threshold")
    ap.add_argument("--min-hits", type=int, default=6, help="min hits of a final candidate")
    ap.add_argument("--min-frag", type=int, default=3, help="min hits of a fragment before merging")
    ap.add_argument("--merge-chi2", type=float, default=12.0, help="fragment merging chi2/ndf cut (0: no merging)")
    ap.add_argument("--target-sigma", type=float, default=0.0, help="target pseudo-point sigma [mm]; 0 = none")
    a = parse_with_config(ap, "export")

    model, gcfg, extra = load_checkpoint(a.model)
    mc = model.cfg
    if mc["kind"] != "in":
        sys.exit("only the interaction network ('in') is supported")
    if a.merge_chi2 <= 0:
        sys.exit("--merge-chi2 must be > 0 (the C++ port implements the merge path)")
    fc = FitConfig()
    lines = [f"HELIXML_IN {FORMAT}", f"# exported from {os.path.basename(a.model)}"]
    lines.append("model " + " ".join(f"{k} {int(v) if isinstance(v, bool) else v}" for k, v in mc.items()))
    lines.append("graph " + " ".join(f"{k} {v!r}" for k, v in gcfg.items()))
    lines.append("node_features " + " ".join(node_feature_names(gcfg)))
    lines.append("edge_features " + " ".join(edge_feature_names(gcfg)))
    trk = dict(thr=a.thr, node_thr=-1.0 if a.node_thr is None else a.node_thr, min_hits=a.min_hits,
               min_frag=a.min_frag, merge_chi2=a.merge_chi2, target_sigma=a.target_sigma,
               n_gn=fc.n_gn, zphi_sigma_cut=fc.zphi_sigma_cut, min_sigma=fc.min_sigma,
               outlier_pull=fc.outlier_pull, max_slope=fc.max_slope, merge_min_used_frac=0.85,
               merge_target_sigma=100.0)
    lines.append("tracking " + " ".join(f"{k} {v!r}" for k, v in trk.items()))
    for name, t in model.state_dict().items():
        arr = t.detach().cpu().numpy().astype(np.float32)
        lines.append(f"tensor {name} {arr.ndim} " + " ".join(str(d) for d in arr.shape))
        flat = arr.reshape(-1)
        for i in range(0, len(flat), 16):
            lines.append(" ".join("%.9g" % v for v in flat[i:i + 16]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {a.out} ({os.path.getsize(a.out)/1e3:.0f} kB, {sum(t.numel() for t in model.state_dict().values())} parameters)")


if __name__ == "__main__":
    main()
