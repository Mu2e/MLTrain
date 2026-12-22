"""Track building from edge scores and seed fitting.

``build_candidates`` : threshold edges, union-find connected components, minimum hit count.
``fit_helix``        : weighted circle fit (Kasa start + Gauss-Newton geometric refinement, error
                       model of AgnosticHelixFinder, optional target pseudo-point) and a phi-z line
                       fit with 2pi-ambiguity resolution and outlier rejection.
``refine_candidates``: optionally split merged components by iterative circle-outlier removal.

Helix convention: phi(z) = fz0 + z / lambda with phi the azimuth about the circle center, so
``lambda = dz/dphi`` (signed, mm/rad), pT = 0.2998 * B * R, pz = pT * lambda / R,
p = pT * sqrt(1 + (lambda/R)^2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

CB = 0.299792458  # MeV/c per (T mm)


@dataclass
class Candidate:
    """Track candidate: node indices into the sample / graph, plus optional fit."""
    nodes: np.ndarray
    score: float = 1.0
    fit: Optional[Dict[str, float]] = None


@dataclass
class FitConfig:
    bz: float = 1.0
    min_hits: int = 6
    target_sigma: Optional[float] = None   # sigma [mm] of the (0,0) pseudo-point; None = no constraint
    n_gn: int = 3                          # Gauss-Newton circle iterations
    zphi_sigma_cut: float = 3.0            # outlier cut in the phi-z fit (sigma)
    min_sigma: float = 1.0                 # floor on hit error [mm]
    split_chi2: Optional[float] = None     # circle chi2/ndf above which a candidate is split
    split_max_iter: int = 20
    outlier_pull: float = 4.0              # circle-pull cut for hit removal in the seed fit
    max_slope: float = 0.02                # |1/lambda| scan range [rad/mm] (lambda >= 50 mm/rad)
    # target refit (as AgnosticHelixFinder targetRefitSigma): if the fit fails or has |d0| above
    # target_refit_d0 [mm], refit with the (0,0) pseudo-point of sigma target_refit_sigma and keep the
    # refit if both chi2/ndf <= target_refit_chi2 and it uses at least as many hits. None = off.
    target_refit_d0: Optional[float] = None
    target_refit_sigma: float = 30.0
    target_refit_chi2: float = 3.0


# ------------------------------------------------------------------------------------ union-find
def _find(parent, a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def connected_components(n: int, edges: np.ndarray) -> np.ndarray:
    """Union-find labels (0..ncomp-1) of ``n`` nodes joined by ``edges`` (2, E)."""
    parent = list(range(n))
    for a, b in zip(edges[0].tolist(), edges[1].tolist()):
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[rb] = ra
    roots = np.array([_find(parent, i) for i in range(n)])
    _, lab = np.unique(roots, return_inverse=True)
    return lab


def build_candidates(edge_index: np.ndarray, edge_score: Optional[np.ndarray], n_nodes: int,
                     thr: float = 0.5, min_hits: int = 6, node_score: Optional[np.ndarray] = None,
                     node_thr: Optional[float] = None) -> List[Candidate]:
    """Connected components of the graph of edges with ``edge_score > thr``.

    Nodes with ``node_score < node_thr`` (if given) are dropped first. Components with fewer than
    ``min_hits`` nodes are discarded. ``score`` is the mean edge score inside the component.
    """
    keep = np.ones(n_nodes, bool)
    if node_score is not None and node_thr is not None:
        keep = node_score > node_thr
    if edge_score is None:   # node-only model: one candidate with all accepted hits
        idx = np.nonzero(keep)[0]
        if len(idx) < min_hits:
            return []
        ns = float(np.mean(node_score[idx])) if node_score is not None else 1.0
        return [Candidate(nodes=idx, score=ns)]
    m = (edge_score > thr) & keep[edge_index[0]] & keep[edge_index[1]]
    e = edge_index[:, m]
    if e.shape[1] == 0:
        return []
    lab = connected_components(n_nodes, e)
    out = []
    es = edge_score[m]
    lab_e = lab[e[0]]
    for c in np.unique(lab_e):
        nodes = np.nonzero((lab == c))[0]
        nodes = nodes[np.isin(nodes, e)]
        if len(nodes) >= min_hits:
            out.append(Candidate(nodes=nodes, score=float(es[lab_e == c].mean())))
    return out


# ------------------------------------------------------------------------------------ circle fit
def hit_circle_err2(x, y, ux, uy, ures, vres, xc, yc, min_sigma=1.0):
    """AgnosticHelixFinder error model: err2 = wireVar*(1-cos2) + transVar*cos2, cos = angle between
    the radial vector from the circle center and the direction perpendicular to the wire."""
    dx, dy = x - xc, y - yc
    vx, vy = -uy, ux
    cos2 = (dx * vx + dy * vy) ** 2 / np.maximum(dx * dx + dy * dy, 1e-12)
    return np.maximum(ures ** 2 * (1 - cos2) + vres ** 2 * cos2, min_sigma ** 2), cos2


def _kasa(x, y, w):
    """Weighted Kasa circle fit (linear least squares); returns (xc, yc, R)."""
    sw = w.sum()
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    u, v = x - mx, y - my
    suu, svv, suv = (w * u * u).sum(), (w * v * v).sum(), (w * u * v).sum()
    suuu, svvv = (w * u * u * u).sum(), (w * v * v * v).sum()
    suvv, svuu = (w * u * v * v).sum(), (w * v * u * u).sum()
    a = np.array([[suu, suv], [suv, svv]])
    b = 0.5 * np.array([suuu + suvv, svvv + svuu])
    det = suu * svv - suv * suv
    if abs(det) < 1e-9 * max(suu * svv, 1e-12):
        return None
    uc, vc = np.linalg.solve(a, b)
    R = np.sqrt(uc * uc + vc * vc + (suu + svv) / sw)
    return mx + uc, my + vc, R


def fit_circle(x, y, ux, uy, ures, vres, cfg: FitConfig):
    """Weighted circle fit with optional target constraint.

    Returns dict(xc, yc, R, chi2ndf, err2, resid) or None. The error model is evaluated from an
    initial (unweighted-by-cos) fit, the circle is refit, and the error model is updated again.
    """
    px, py = x.astype(np.float64), y.astype(np.float64)
    ex = np.maximum(0.5 * (ures ** 2 + vres ** 2), cfg.min_sigma ** 2)
    ux, uy = ux.astype(np.float64), uy.astype(np.float64)
    if cfg.target_sigma:
        px = np.append(px, 0.0)
        py = np.append(py, 0.0)
    n_real = len(x)
    err2 = np.append(ex, cfg.target_sigma ** 2) if cfg.target_sigma else ex.copy()
    c = _kasa(px, py, 1.0 / err2)
    if c is None:
        return None
    xc, yc, R = c
    for it in range(cfg.n_gn + 1):          # it == 0: refit with the cos-dependent error model
        e2, _ = hit_circle_err2(x, y, ux, uy, ures, vres, xc, yc, cfg.min_sigma)
        err2 = np.append(e2, cfg.target_sigma ** 2) if cfg.target_sigma else e2
        if it == 0:
            c = _kasa(px, py, 1.0 / err2)
            if c is None:
                return None
            xc, yc, R = c
            continue
        dx, dy = px - xc, py - yc
        d = np.maximum(np.hypot(dx, dy), 1e-9)
        res = d - R
        J = np.stack([-dx / d, -dy / d, -np.ones_like(d)], axis=1)
        wj = J / err2[:, None]
        A = J.T @ wj + 1e-9 * np.eye(3)
        try:
            step = np.linalg.solve(A, -(wj.T @ res))
        except np.linalg.LinAlgError:
            break
        xc, yc, R = xc + step[0], yc + step[1], R + step[2]
        if R <= 1.0 or R > 1e6:
            return None
    e2, _ = hit_circle_err2(x, y, ux, uy, ures, vres, xc, yc, cfg.min_sigma)
    err2 = np.append(e2, cfg.target_sigma ** 2) if cfg.target_sigma else e2
    res = np.hypot(px - xc, py - yc) - R
    ndf = max(len(px) - 3, 1)
    chi2 = float(np.sum(res ** 2 / err2))
    return dict(xc=float(xc), yc=float(yc), R=float(R), chi2ndf=chi2 / ndf,
                err2=e2, resid=res[:n_real], pull=res[:n_real] / np.sqrt(e2))


# ------------------------------------------------------------------------------------ phi-z fit
def fit_phiz(phi, z, sigma_phi, cfg: FitConfig):
    """Fit phi = fz0 + z/lambda with 2pi ambiguity resolution and outlier rejection.

    Returns dict(fz0, lam, chi2ndf, inl (bool mask), nunw) or None.
    """
    n = len(z)
    if n < 3 or np.ptp(z) < 50:
        return None
    o = np.argsort(z, kind="stable")
    zs, ps, ss = z[o].astype(np.float64), phi[o].astype(np.float64), sigma_phi[o]
    # 2pi ambiguity: hits come in arcs separated by gaps where the helix leaves the tracker annulus,
    # so np.unwrap is unreliable. Scan the slope 1/lambda for the maximum phase coherence
    # |sum_i exp(i (phi_i - s z_i))| (periodogram), then refine; remaining 2pi shifts of single hits are
    # resolved against the fitted line below.
    wc = 1.0 / np.maximum(ss, 1e-3)
    def coherence(S):
        c = (wc[:, None] * np.exp(1j * (ps[:, None] - S[None, :] * zs[:, None]))).sum(axis=0)
        return np.abs(c), np.angle(c)
    S = np.linspace(-cfg.max_slope, cfg.max_slope, 801)
    amp, _ = coherence(S)
    s0 = S[np.argmax(amp)]
    S2 = s0 + np.linspace(-1.5 * (S[1] - S[0]), 1.5 * (S[1] - S[0]), 61)
    amp2, ang2 = coherence(S2)
    k0 = int(np.argmax(amp2))
    slope, icpt = float(S2[k0]), float(ang2[k0])
    w = 1.0 / np.maximum(ss, 1e-3) ** 2
    inl = np.ones(n, bool)
    for _ in range(4):
        pred = icpt + slope * zs
        # resolve the 2pi ambiguity of every point relative to the current line
        k = np.round((pred - ps) / (2 * np.pi))
        un = ps + 2 * np.pi * k
        res = un - pred
        pull = res / ss
        s = max(1.4826 * np.median(np.abs(pull[inl] - np.median(pull[inl]))), 1.0) if inl.sum() > 3 else 1.0
        inl = np.abs(pull) < cfg.zphi_sigma_cut * s
        if inl.sum() < 3 or np.ptp(zs[inl]) < 50:
            return None
        W = w[inl]
        A = np.stack([np.ones(inl.sum()), zs[inl]], axis=1)
        cov = np.linalg.inv(A.T @ (A * W[:, None]) + 1e-12 * np.eye(2))
        icpt, slope = cov @ (A.T @ (W * un[inl]))
    res = (un - (icpt + slope * zs))[inl]
    chi2 = float(np.sum(w[inl] * res ** 2)) / max(inl.sum() - 2, 1)
    mask = np.zeros(n, bool)
    mask[o[inl]] = True
    if abs(slope) < 1e-7:
        return None
    return dict(fz0=float(icpt), lam=float(1.0 / slope), chi2ndf=chi2, inl=mask)


def helix_derived(R, xc, yc, lam, bz=1.0):
    """pt, p, d0 (rc - R, negative if the axis is inside the circle), helicity from circle + lambda."""
    pt = CB * bz * R
    p = pt * np.sqrt(1.0 + (lam / R) ** 2)
    d0 = np.hypot(xc, yc) - R
    return pt, p, d0, int(np.sign(lam)) if lam != 0 else 0


def _circle_pulls(c, x, y, ux, uy, ures, vres, cfg):
    e2, cos2 = hit_circle_err2(x, y, ux, uy, ures, vres, c["xc"], c["yc"], cfg.min_sigma)
    return (np.hypot(x - c["xc"], y - c["yc"]) - c["R"]) / np.sqrt(e2), cos2


def fit_helix(raw: np.ndarray, nodes: np.ndarray, cfg: FitConfig = FitConfig()) -> Optional[Dict]:
    """Seed fit (:func:`_fit_helix_once`) plus the optional target refit of :class:`FitConfig`."""
    f = _fit_helix_once(raw, nodes, cfg)
    if cfg.target_refit_d0 is None or (f is not None and abs(f["d0"]) <= cfg.target_refit_d0):
        return f
    tc = FitConfig(**{**cfg.__dict__, "target_sigma": cfg.target_refit_sigma, "target_refit_d0": None})
    g = _fit_helix_once(raw, nodes, tc)
    if g is None or g["chi2xy"] > cfg.target_refit_chi2 or g["chi2zphi"] > cfg.target_refit_chi2:
        return f
    if f is not None and g["nused"] < f["nused"]:
        return f
    g["target_refit"] = True
    return g


def _fit_helix_once(raw: np.ndarray, nodes: np.ndarray, cfg: FitConfig = FitConfig()) -> Optional[Dict]:
    """Seed fit of one candidate. ``raw`` is the (N, 10) array of the graph (RAW_COLUMNS).

    Hits with circle pull > ``cfg.outlier_pull`` are removed iteratively (the candidate's ``nodes``
    are unchanged; the hits used are returned as ``used`` mask), then the phi-z fit rejects hits
    inconsistent with the line and the circle is refitted on the survivors.
    """
    r = raw[nodes]
    x, y, z = r[:, 0].astype(np.float64), r[:, 1].astype(np.float64), r[:, 2].astype(np.float64)
    ux, uy, ures, vres = r[:, 4], r[:, 5], r[:, 6], r[:, 7]
    n = len(nodes)
    if n < max(cfg.min_hits, 4):
        return None
    use = np.ones(n, bool)
    c = None
    for _ in range(4):
        c = fit_circle(x[use], y[use], ux[use], uy[use], ures[use], vres[use], cfg)
        if c is None:
            return None
        pull, _ = _circle_pulls(c, x, y, ux, uy, ures, vres, cfg)
        new = np.abs(pull) < cfg.outlier_pull
        if new.sum() < max(cfg.min_hits, 4) or (new == use).all():
            break
        use = new
    zp = None
    for rnd in range(2):
        phi = np.arctan2(y - c["yc"], x - c["xc"])
        _, cos2 = hit_circle_err2(x, y, ux, uy, ures, vres, c["xc"], c["yc"], cfg.min_sigma)
        sig_phi = np.sqrt(np.maximum(ures ** 2 * cos2 + vres ** 2 * (1 - cos2), cfg.min_sigma ** 2)) / c["R"]
        zp = fit_phiz(phi[use], z[use], sig_phi[use], cfg)
        if zp is None:
            return None
        if rnd == 1:
            break
        keep = np.nonzero(use)[0][zp["inl"]]
        if len(keep) < max(cfg.min_hits, 4) or len(keep) == use.sum():
            break
        use = np.zeros(n, bool)
        use[keep] = True
        c2 = fit_circle(x[use], y[use], ux[use], uy[use], ures[use], vres[use], cfg)
        if c2 is None:
            break
        c = c2
    pt, p, d0, hel = helix_derived(c["R"], c["xc"], c["yc"], zp["lam"], cfg.bz)
    return dict(R=c["R"], xc=c["xc"], yc=c["yc"], lam=zp["lam"], fz0=zp["fz0"], pt=pt, p=p, d0=d0,
                helicity=hel, chi2xy=c["chi2ndf"], chi2zphi=zp["chi2ndf"], nhits=n,
                nused=int(use.sum()), pull=_circle_pulls(c, x, y, ux, uy, ures, vres, cfg)[0], used=use)


def refine_candidates(raw: np.ndarray, cands: Sequence[Candidate], cfg: FitConfig = FitConfig(),
                      depth: int = 2) -> List[Candidate]:
    """Fit all candidates; split those with a bad circle chi2 by removing outliers iteratively.

    Hits removed until chi2/ndf < ``cfg.split_chi2`` form a leftover set that is fitted as a new
    candidate (recursively up to ``depth``) if it still has ``min_hits`` hits.
    """
    out: List[Candidate] = []
    for c in cands:
        nodes = c.nodes
        fit = fit_helix(raw, nodes, cfg)
        if cfg.split_chi2 is None or fit is None or fit["chi2xy"] <= cfg.split_chi2 or depth <= 0:
            c2 = Candidate(nodes=nodes, score=c.score, fit=fit)
            out.append(c2)
            continue
        keep = np.ones(len(nodes), bool)
        for _ in range(cfg.split_max_iter):
            if keep.sum() <= cfg.min_hits:
                break
            f = fit_helix(raw, nodes[keep], cfg)
            if f is None or f["chi2xy"] <= cfg.split_chi2:
                break
            pulls = np.abs(f["pull"])
            keep[np.nonzero(keep)[0][np.argmax(pulls)]] = False
        main = Candidate(nodes=nodes[keep], score=c.score, fit=fit_helix(raw, nodes[keep], cfg))
        out.append(main)
        rest = nodes[~keep]
        if len(rest) >= cfg.min_hits:
            out.extend(refine_candidates(raw, [Candidate(nodes=rest, score=c.score)], cfg, depth - 1))
    return out


def merge_candidates(raw: np.ndarray, cands: Sequence[Candidate], cfg: FitConfig = FitConfig(),
                     chi2xy: float = 12.0, chi2zphi: float = 12.0, min_used_frac: float = 0.85) -> List[Candidate]:
    """Greedily merge fragments of one looping track.

    A helix leaves the tracker annulus for part of each turn, so with a short edge range (few planes)
    the network sees separate arcs. Two candidates are merged when the joint helix fit (target-origin
    pseudo-point is used, sigma = ``cfg.target_sigma`` or 100 mm) has circle chi2/ndf < ``chi2xy``,
    phi-z chi2/ndf < ``chi2zphi`` and keeps >= ``min_used_frac`` of the hits. Returns candidates
    with fits (fragments with fewer than ``cfg.min_hits`` hits are dropped at the end).
    """
    mc = FitConfig(**{**cfg.__dict__, "target_sigma": cfg.target_sigma or 100.0, "min_hits": 4,
                       "target_refit_d0": None})
    cl = [Candidate(nodes=c.nodes, score=c.score) for c in cands]
    while len(cl) > 1:
        best, bij, bf = None, None, None
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                nodes = np.union1d(cl[i].nodes, cl[j].nodes)
                f = fit_helix(raw, nodes, mc)
                if f is None or f["chi2xy"] > chi2xy or f["chi2zphi"] > chi2zphi or f["nused"] < min_used_frac * len(nodes):
                    continue
                if best is None or f["chi2xy"] < best:
                    best, bij, bf = f["chi2xy"], (i, j), nodes
        if bij is None:
            break
        i, j = bij
        sc = 0.5 * (cl[i].score + cl[j].score)
        cl = [c for k, c in enumerate(cl) if k not in (i, j)] + [Candidate(nodes=bf, score=sc)]
    out = []
    for c in cl:
        if len(c.nodes) >= cfg.min_hits:
            out.append(Candidate(nodes=c.nodes, score=c.score, fit=fit_helix(raw, c.nodes, cfg)))
    return out
