"""Per-time-cluster graph construction (vectorized numpy).

Nodes are combo hits; edges connect hit pairs that are close in plane / time / azimuth. Edges are
oriented from the lower to the higher (plane, face) so that edge features have a definite sign.

Node features (:data:`NODE_FEATURES`), all roughly O(1):
  x, y, z, r, cos(phi), sin(phi), t - tc_t0, edep, nsh, ures, vres, ux, uy, bkg-flag.
Edge features (:data:`EDGE_FEATURES`):
  dz, dphi, dr, dt, dphi/dz, kappa, dphic_dz where kappa is the signed curvature (1/R) of the circle
  through the origin (target axis), hit i and hit j (Menger formula), and dphic_dz is the turning
  angle of that circle between the two hits divided by dz, i.e. the phi-z slope (1/lambda) the
  target-origin hypothesis predicts. A real target-origin helix has the same kappa and dphic_dz on
  all its edges, and dphi/dz close to dphic_dz.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional

import numpy as np

from .truth import Truth, TruthConfig, label_sample, edge_labels

# bit numbering of StrawHitFlag (Offline/RecoDataProducts/inc/StrawHitFlag.hh):
# stereo=0, energysel=1, radsel=2, timesel=3, bkgclust=5, bkg=6, isolated=7, outlier=8, other=9
BKG_BIT = 6

NODE_FEATURES = ["x", "y", "z", "r", "cosphi", "sinphi", "dt", "edep", "nsh", "ures", "vres",
                 "ux", "uy", "bkg"]
EDGE_FEATURES = ["dz", "dphi", "dr", "dt", "dphi_dz", "kappa", "dphic_dz"]
RAW_COLUMNS = ["x", "y", "z", "t", "ux", "uy", "ures", "vres", "plane", "face"]

# Optional extended feature set ``GraphConfig.feature_set == "v2"`` (default "v1" = the lists above,
# unchanged). The extra raw columns are appended after RAW_COLUMNS (tracking only uses the first 10).
RAW_EXTRA = ["tcorr", "tres", "wdist", "qual"]
NODE_FEATURES_V2 = NODE_FEATURES + ["dtc", "tres", "wdist", "qual", "ncl1", "ncl2"]
EDGE_FEATURES_V2 = EDGE_FEATURES + ["dtc", "dphi_res", "ntri"]


def node_feature_names(cfg) -> List[str]:
    """Node feature names of a GraphConfig (or its dict) -- the model input size is their number."""
    fs = cfg.get("feature_set", "v1") if isinstance(cfg, dict) else cfg.feature_set
    return list(NODE_FEATURES_V2 if fs == "v2" else NODE_FEATURES)


def edge_feature_names(cfg) -> List[str]:
    fs = cfg.get("feature_set", "v1") if isinstance(cfg, dict) else cfg.feature_set
    return list(EDGE_FEATURES_V2 if fs == "v2" else EDGE_FEATURES)


@dataclass
class GraphConfig:
    """Graph construction parameters."""
    max_dplane: int = 3        # edges with 0 < |dplane| <= max_dplane (+ same plane, other face)
    tau: float = 30.0          # |dt| cut [ns] on h_t
    phimax: float = 1.2        # |wrapped dphi| cut [rad]
    bkg_bit: int = BKG_BIT     # bit of h_flag used as bkg node feature (-1: feature set to 0)
    feature_set: str = "v1"    # "v1": NODE_FEATURES/EDGE_FEATURES; "v2": + NODE_FEATURES_V2/EDGE_FEATURES_V2
    ncl_dphi: float = 0.3      # v2 local-neighbour counts: |dphi| window [rad]
    # normalization constants (features are divided by these)
    pos_scale: float = 700.0
    z_scale: float = 1500.0
    t_scale: float = 30.0
    edep_scale: float = 0.004  # MeV
    ures_scale: float = 20.0
    vres_scale: float = 3.0
    dz_scale: float = 300.0
    dr_scale: float = 300.0
    kappa_scale: float = 300.0  # 1/mm -> R=300 mm gives 1
    dz_clamp: float = 20.0      # |dz| floor [mm] for the slope features
    tres_scale: float = 5.0     # v2: h_tres [ns]
    wdist_scale: float = 2.5    # v2: h_wdist [mm]
    cnt_scale: float = 4.0      # v2: neighbour / triangle counts

    def to_dict(self):
        return asdict(self)


@dataclass
class Graph:
    """One time-cluster graph. ``raw`` columns follow :data:`RAW_COLUMNS` (unnormalized)."""
    x: np.ndarray            # (N, F) float32
    edge_index: np.ndarray   # (2, E) int64
    edge_attr: np.ndarray    # (E, Fe) float32
    raw: np.ndarray          # (N, len(RAW_COLUMNS)) float32
    y_node: Optional[np.ndarray] = None
    y_edge: Optional[np.ndarray] = None
    pid: Optional[np.ndarray] = None   # (N,) trackable particle index or -1
    pnh: Optional[np.ndarray] = None   # (N,) combo hits in the TC of the node's trackable particle, 0 if none

    @property
    def n_nodes(self):
        return self.x.shape[0]

    @property
    def n_edges(self):
        return self.edge_index.shape[1]

    def to_dict(self) -> Dict[str, np.ndarray]:
        d = dict(x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr, raw=self.raw)
        for k in ("y_node", "y_edge", "pid", "pnh"):
            v = getattr(self, k)
            if v is not None:
                d[k] = v
        return d

    @staticmethod
    def from_dict(d) -> "Graph":
        return Graph(x=d["x"], edge_index=d["edge_index"], edge_attr=d["edge_attr"], raw=d["raw"],
                     y_node=d.get("y_node"), y_edge=d.get("y_edge"), pid=d.get("pid"),
                     pnh=d.get("pnh"))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def circle_through_origin(x1, y1, x2, y2):
    """Signed curvature (1/mm) of the circle through (0,0), (x1,y1), (x2,y2); 0 if collinear."""
    cross = x1 * y2 - x2 * y1
    d01 = np.hypot(x1, y1)
    d02 = np.hypot(x2, y2)
    d12 = np.hypot(x2 - x1, y2 - y1)
    den = d01 * d02 * d12
    return np.where(den > 1e-6, 2.0 * cross / np.maximum(den, 1e-6), 0.0), d12


def node_arrays(hits: Dict[str, np.ndarray], t0: float, cfg: GraphConfig):
    """Return (features (N,F) float32, raw (N,10) float32) for the hit dict of a sample."""
    x, y, z = (hits[k].astype(np.float64) for k in ("h_x", "h_y", "h_z"))
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    dt = hits["h_t"].astype(np.float64) - t0
    if cfg.bkg_bit >= 0 and "h_flag" in hits:
        bkg = ((hits["h_flag"].astype(np.int64) >> cfg.bkg_bit) & 1).astype(np.float64)
    else:
        bkg = np.zeros_like(x)
    feats = np.stack([
        x / cfg.pos_scale, y / cfg.pos_scale, z / cfg.z_scale, r / cfg.pos_scale,
        np.cos(phi), np.sin(phi), dt / cfg.t_scale, hits["h_edep"] / cfg.edep_scale,
        hits["h_nsh"] / 2.0, hits["h_ures"] / cfg.ures_scale, hits["h_vres"] / cfg.vres_scale,
        hits["h_ux"], hits["h_uy"], bkg], axis=1).astype(np.float32)
    raw = np.stack([x, y, z, hits["h_t"], hits["h_ux"], hits["h_uy"], hits["h_ures"],
                    hits["h_vres"], hits["h_plane"], hits["h_face"]], axis=1).astype(np.float32)
    if cfg.feature_set == "v2":
        ex = np.stack([hits["h_tcorr"], hits["h_tres"], hits["h_wdist"], hits["h_qual"]],
                      axis=1).astype(np.float32)
        raw = np.concatenate([raw, ex], axis=1)
        feats = np.concatenate([feats, np.stack([
            (ex[:, 0] - t0) / cfg.t_scale, ex[:, 1] / cfg.tres_scale, ex[:, 2] / cfg.wdist_scale,
            ex[:, 3]], axis=1).astype(np.float32)], axis=1)
    return feats, raw


def build_edges(raw: np.ndarray, cfg: GraphConfig):
    """Candidate edges and their features from the raw node array.

    Returns (edge_index (2,E) int64, edge_attr (E,7) float32).
    """
    n = raw.shape[0]
    if n < 2:
        return np.zeros((2, 0), np.int64), np.zeros((0, len(edge_feature_names(cfg))), np.float32)
    x, y, z, t = raw[:, 0].astype(np.float64), raw[:, 1].astype(np.float64), raw[:, 2], raw[:, 3]
    plane = raw[:, 8].astype(np.int32)
    face = raw[:, 9].astype(np.int32)
    phi = np.arctan2(y, x)
    key = plane * 2 + face
    i, j = np.triu_indices(n, 1)
    dpl = np.abs(plane[j] - plane[i])
    m = ((dpl > 0) & (dpl <= cfg.max_dplane)) | ((dpl == 0) & (face[i] != face[j]))
    i, j = i[m], j[m]
    # orient from the lower (plane, face) to the higher
    sw = key[i] > key[j]
    i, j = np.where(sw, j, i), np.where(sw, i, j)
    dt = t[j].astype(np.float64) - t[i]
    dphi = _wrap(phi[j] - phi[i])
    m = (np.abs(dt) < cfg.tau) & (np.abs(dphi) < cfg.phimax)
    i, j, dt, dphi = i[m], j[m], dt[m], dphi[m]
    dz = (z[j] - z[i]).astype(np.float64)
    dr = np.hypot(x[j], y[j]) - np.hypot(x[i], y[i])
    dzc = np.where(np.abs(dz) < cfg.dz_clamp, np.where(dz >= 0, cfg.dz_clamp, -cfg.dz_clamp), dz)
    kappa, chord = circle_through_origin(x[i], y[i], x[j], y[j])
    dphic = 2.0 * np.arcsin(np.clip(0.5 * kappa * chord, -1.0, 1.0))
    feats = np.stack([dz / cfg.dz_scale, dphi / cfg.phimax, dr / cfg.dr_scale, dt / cfg.tau,
                      np.clip(dphi / dzc * 200.0, -5, 5), np.clip(kappa * cfg.kappa_scale, -5, 5),
                      np.clip(dphic / dzc * 200.0, -5, 5)], axis=1).astype(np.float32)
    if cfg.feature_set == "v2":
        dtc = raw[j, 10].astype(np.float64) - raw[i, 10]
        A = np.zeros((n, n), np.float32)
        A[i, j] = 1.0
        A = A + A.T
        ntri = (A @ A)[i, j]       # hits connected to both end hits
        ex = np.stack([np.clip(dtc / cfg.tau, -3, 3), np.clip((dphi - dphic) / cfg.phimax, -3, 3),
                       ntri / cfg.cnt_scale], axis=1).astype(np.float32)
        feats = np.concatenate([feats, ex], axis=1)
    return np.stack([i, j]).astype(np.int64), feats


def local_counts(raw: np.ndarray, edge_index: np.ndarray, cfg: GraphConfig) -> np.ndarray:
    """v2 node features (N, 2): number of hits within +-1 / +-2 planes (same plane, other face
    included) that are within |dphi| < ncl_dphi and |dt| < tau; / cnt_scale."""
    n = raw.shape[0]
    if n < 2:
        return np.zeros((n, 2), np.float32)
    phi = np.arctan2(raw[:, 1].astype(np.float64), raw[:, 0].astype(np.float64))
    dpl = np.abs(raw[:, 8][:, None] - raw[:, 8][None, :])
    dph = np.abs(_wrap(phi[:, None] - phi[None, :]))
    dtm = np.abs(raw[:, 3][:, None].astype(np.float64) - raw[:, 3][None, :])
    ok = (dph < cfg.ncl_dphi) & (dtm < cfg.tau) & ~np.eye(n, dtype=bool)
    c1 = (ok & (dpl <= 1)).sum(1)
    c2 = (ok & (dpl <= 2)).sum(1)
    return (np.stack([c1, c2], axis=1) / cfg.cnt_scale).astype(np.float32)


def build_graph(hits: Dict[str, np.ndarray], t0: float, cfg: GraphConfig = GraphConfig()) -> Graph:
    """Nodes + edges (+ features) for the hits of one time cluster."""
    feats, raw = node_arrays(hits, t0, cfg)
    ei, ea = build_edges(raw, cfg)
    if cfg.feature_set == "v2":
        feats = np.concatenate([feats, local_counts(raw, ei, cfg)], axis=1)
    return Graph(x=feats, edge_index=ei, edge_attr=ea, raw=raw)


def sample_to_graph(sample, cfg: GraphConfig = GraphConfig(),
                    tcfg: TruthConfig = TruthConfig(), with_truth: bool = True):
    """Build the graph of a TCSample and (optionally) attach labels. Returns (graph, truth)."""
    g = build_graph(sample.hits, sample.t0, cfg)
    tr = None
    if with_truth and "h_mcp" in sample.hits:
        tr = label_sample(sample, tcfg)
        g.pid = tr.hit_pid.astype(np.int32)
        if len(tr.n_tc_hits):
            g.pnh = np.where(g.pid >= 0, tr.n_tc_hits[np.maximum(g.pid, 0)], 0).astype(np.float32)
        else:   # no particle in this time cluster
            g.pnh = np.zeros(g.n_nodes, np.float32)
        g.y_node = tr.node_label
        g.y_edge = edge_labels(tr.hit_pid, g.edge_index)
    return g, tr


def time_build(hits: Dict[str, np.ndarray], t0: float, cfg: GraphConfig = GraphConfig(),
               n_rep: int = 5) -> float:
    """Median wall time [s] of :func:`build_graph` for one time cluster (single call, no cache)."""
    ts = []
    for _ in range(n_rep):
        a = time.perf_counter()
        build_graph(hits, t0, cfg)
        ts.append(time.perf_counter() - a)
    return float(np.median(ts))


def graph_stats(graphs: List[Graph]) -> Dict[str, float]:
    """Summary of graph sizes and (if labelled) edge / node purity."""
    nn = np.array([g.n_nodes for g in graphs])
    ne = np.array([g.n_edges for g in graphs])
    out = {"n_graphs": len(graphs), "nodes_mean": float(nn.mean()), "nodes_max": int(nn.max()),
           "edges_mean": float(ne.mean()), "edges_max": int(ne.max()),
           "edges_per_node": float(ne.sum() / max(nn.sum(), 1))}
    lab = [g for g in graphs if g.y_edge is not None]
    if lab:
        ye = np.concatenate([g.y_edge for g in lab])
        yn = np.concatenate([g.y_node for g in lab])
        out["true_edge_fraction"] = float(ye.mean()) if len(ye) else 0.0
        out["true_node_fraction"] = float(yn.mean()) if len(yn) else 0.0
    return out
