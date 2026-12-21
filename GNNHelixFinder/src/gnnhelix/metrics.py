"""Matching of track candidates to truth particles and summary metrics.

One code path for every algorithm: an algorithm yields, for each time-cluster sample, a list of
:class:`Cand` (set of hit positions in the sample + optional helix parameters). A candidate matches
trackable particle P if >= ``purity`` of its hits come from P and it contains >= ``completeness`` of
P's hits in the sample (defaults 0.5 / 0.5). Candidates below ``min_hits`` are dropped for all
algorithms alike.

Per category: efficiency (denominator: trackable particles in a TC) overall and vs p and cos(theta).
Per TC: candidates, fakes (candidates matching no trackable particle) and duplicates (additional
candidates matching an already matched particle). Residuals (reco - truth) of the best matching
candidate: dp/p, dR/R, d(lambda) [mm/rad], d(d0) [mm].
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .tracking import CB, helix_derived
from .truth import CATEGORIES, Truth


@dataclass
class MatchConfig:
    purity: float = 0.5
    completeness: float = 0.5
    min_hits: int = 6
    p_edges: Sequence[float] = tuple(range(40, 141, 10))
    cos_edges: Sequence[float] = tuple(np.linspace(-1, 1, 11))
    bz: float = 1.0


@dataclass
class Cand:
    """A candidate: positions into the sample hit arrays and (optionally) helix parameters.

    ``params`` keys: R, xc, yc, lam (dz/dphi), and optionally p, d0.
    ``mcp`` is the helix's own majority particle (ntuple APR/CPR only; -1 otherwise).
    """
    nodes: np.ndarray
    params: Optional[Dict[str, float]] = None
    mcp: int = -1


# ------------------------------------------------------------------ candidates from tracking / ntuple
def cands_from_tracking(cands) -> List[Cand]:
    """Convert :class:`gnnhelix.tracking.Candidate` objects (fitted or not)."""
    out = []
    for c in cands:
        f = c.fit
        par = None if f is None else dict(R=f["R"], xc=f["xc"], yc=f["yc"], lam=f["lam"], p=f["p"], d0=f["d0"])
        out.append(Cand(nodes=np.asarray(c.nodes), params=par))
    return out


def cands_from_ntuple(sample, kind: str, bz: float = 1.0, require_tc: bool = True) -> List[Cand]:
    """APR (``kind='apr'``, ah_*, h_apr) or CPR (``'cpr'``, ch_*, h_cpr) helices restricted to the
    hits of this sample. APR helices are assigned to the TC by ``ah_tc``; CPR helices (no TC index)
    are kept if they own at least one hit of this sample."""
    pre, hb = {"apr": ("ah_", "h_apr"), "cpr": ("ch_", "h_cpr")}[kind]
    H = {"apr": sample.apr, "cpr": sample.cpr}[kind]
    if not H or pre + "R" not in H or hb not in sample.hits:
        return []
    out = []
    bits = sample.hits[hb].astype(np.int64)
    in_tc = getattr(sample, "in_tc", None)
    for i in range(len(H[pre + "R"])):
        tci = int(H[pre + "tc"][i]) if pre + "tc" in H else -1
        if kind == "apr" and require_tc and tci >= 0 and tci != sample.tc:
            continue
        nodes = np.nonzero((bits >> i) & 1)[0]
        if len(nodes) == 0:
            continue
        # no TC index (CPR, or ah_tc == -1 in the first dumps): keep the helix in the TC that holds
        # the majority of its combo hits
        if tci < 0 and require_tc and pre + "nch" in H:
            nin = int(np.count_nonzero(in_tc[nodes])) if in_tc is not None else len(nodes)
            if 2 * nin < int(H[pre + "nch"][i]):
                continue
        R, xc, yc, lam = (float(H[pre + k][i]) for k in ("R", "xc", "yc", "lambda"))
        pt, p, d0, _ = helix_derived(R, xc, yc, lam, bz)
        out.append(Cand(nodes=nodes, params=dict(R=R, xc=xc, yc=yc, lam=lam, p=p, d0=d0),
                        mcp=int(H[pre + "mcp"][i]) if pre + "mcp" in H else -1))
    return out


def truth_params(parts, i, bz=1.0) -> Dict[str, float]:
    R, xc, yc = (float(parts[k][i]) for k in ("mc_R", "mc_xc", "mc_yc")) if "mc_R" in parts else (np.nan,) * 3
    d0 = float(np.hypot(xc, yc) - R) if np.isfinite(R) else float(parts.get("mc_d0", [np.nan] * (i + 1))[i])
    return dict(p=float(parts["mc_p"][i]), R=R, lam=float(parts["mc_lamr"][i]) if "mc_lamr" in parts else (float(parts["mc_lambda"][i]) if "mc_lambda" in parts else np.nan),
                d0=d0, cos=float(parts["mc_pz"][i] / max(parts["mc_p"][i], 1e-9)))


# ------------------------------------------------------------------ evaluator
class Evaluator:
    """Accumulate matching results for several algorithms over many samples."""

    def __init__(self, algos: Sequence[str], cfg: MatchConfig = MatchConfig()):
        self.cfg = cfg
        self.algos = list(algos)
        self.parts: Dict[str, List[dict]] = {a: [] for a in self.algos}
        self.tcs: Dict[str, List[dict]] = {a: [] for a in self.algos}
        self.resid: Dict[str, List[dict]] = {a: [] for a in self.algos}

    def add(self, sample, truth: Truth, cands: Dict[str, List[Cand]]):
        cfg = self.cfg
        npart = len(truth.category)
        mcp = truth.hit_mcp
        n_all = np.bincount(mcp[mcp >= 0], minlength=npart) if npart else np.zeros(0, int)
        T = np.nonzero(truth.trackable)[0]
        for algo in self.algos:
            cl = [c for c in cands.get(algo, []) if len(c.nodes) >= cfg.min_hits]
            matches = defaultdict(list)   # particle -> [(completeness, cand index)]
            n_fake = 0
            for ci, c in enumerate(cl):
                m = mcp[c.nodes]
                cnt = np.bincount(m[m >= 0], minlength=npart) if npart else np.zeros(0, int)
                best, bi = 0.0, -1
                for p in T:
                    if cnt[p] == 0:
                        continue
                    pur, comp = cnt[p] / len(c.nodes), cnt[p] / max(n_all[p], 1)
                    if pur >= cfg.purity and comp >= cfg.completeness and comp > best:
                        best, bi = comp, p
                if bi < 0:
                    n_fake += 1
                else:
                    matches[bi].append((best, ci))
            n_dup = sum(len(v) - 1 for v in matches.values())
            self.tcs[algo].append(dict(ntrackable=len(T), ncand=len(cl), nfake=n_fake, ndup=n_dup))
            apr_mcp = {c.mcp for c in cands.get(algo, [])}
            for p in T:
                tp = truth_params(sample.parts, p, cfg.bz)
                rec = dict(cat=CATEGORIES[truth.category[p]], p=tp["p"], cos=tp["cos"], d0=tp["d0"],
                           nh=int(n_all[p]), matched=p in matches, ndup=max(len(matches.get(p, [])) - 1, 0),
                           any_mcp=int(p in apr_mcp))
                self.parts[algo].append(rec)
                if p in matches:
                    _, ci = max(matches[p])
                    par = cl[ci].params
                    if par is not None:
                        self.resid[algo].append(dict(
                            cat=rec["cat"], p=tp["p"],
                            dp=(par["p"] - tp["p"]) / tp["p"], dR=(par["R"] - tp["R"]) / tp["R"],
                            dlam=par["lam"] - tp["lam"], dd0=par["d0"] - tp["d0"]))

    # -------------------------------------------------------------- summaries
    @staticmethod
    def _eff(flags):
        n = len(flags)
        if n == 0:
            return dict(n=0, eff=None, err=None)
        k = float(np.sum(flags))
        e = k / n
        return dict(n=n, eff=e, err=float(np.sqrt(max(e * (1 - e), 1e-12) / n)))

    def _binned(self, recs, var, edges, key="matched"):
        v = np.array([r[var] for r in recs])
        f = np.array([r[key] for r in recs], float)
        out = dict(edges=[float(e) for e in edges], n=[], eff=[], err=[])
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = self._eff(f[(v >= lo) & (v < hi)]) if len(v) else self._eff([])
            out["n"].append(s["n"])
            out["eff"].append(s["eff"])
            out["err"].append(s["err"])
        return out

    @staticmethod
    def _resid_stats(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return dict(n=0)
        q16, q50, q84 = np.percentile(x, [16, 50, 84])
        return dict(n=len(x), mean=float(x.mean()), rms=float(x.std()), median=float(q50),
                    sigma68=float(0.5 * (q84 - q16)))

    def summary(self) -> Dict:
        cfg = self.cfg
        res = {}
        for a in self.algos:
            recs = self.parts[a]
            d: Dict[str, dict] = {"categories": {}}
            for cat in list(CATEGORIES) + ["all_target"]:
                if cat == "all_target":
                    cr = [r for r in recs if r["cat"].startswith("target_")]
                else:
                    cr = [r for r in recs if r["cat"] == cat]
                if not cr:
                    continue
                e = self._eff([r["matched"] for r in cr])
                e["vs_p"] = self._binned(cr, "p", cfg.p_edges)
                e["vs_cos"] = self._binned(cr, "cos", cfg.cos_edges)
                e["dup_per_particle"] = float(np.mean([r["ndup"] for r in cr]))
                e["any_mcp_eff"] = float(np.mean([r["any_mcp"] for r in cr]))
                d["categories"][cat] = e
            tc = self.tcs[a]
            nt = max(len(tc), 1)
            d["tc"] = dict(n_tc=len(tc), cands_per_tc=sum(t["ncand"] for t in tc) / nt,
                           fakes_per_tc=sum(t["nfake"] for t in tc) / nt,
                           frac_tc_with_fake=sum(t["nfake"] > 0 for t in tc) / nt,
                           dups_per_tc=sum(t["ndup"] for t in tc) / nt,
                           trackable_per_tc=sum(t["ntrackable"] for t in tc) / nt)
            rr = self.resid[a]
            d["residuals"] = {}
            for cat in ["all_target"] + list(CATEGORIES):
                sel = [r for r in rr if (r["cat"].startswith("target_") if cat == "all_target" else r["cat"] == cat)]
                if sel:
                    d["residuals"][cat] = {k: self._resid_stats([r[k] for r in sel])
                                           for k in ("dp", "dR", "dlam", "dd0")}
            res[a] = d
        return res


def format_table(summary: Dict, cats: Sequence[str] = ("target_e-", "target_e+", "cosmic_mu_down")) -> str:
    """Plain-text efficiency (%, +-stat, [N particles]) and fake / duplicate table of a summary()."""
    lines = [f"{'algo':6s}" + "".join(f"{c:>24s}" for c in cats) + "  fakes/TC  dups/TC  cands/TC"]
    for a, d in summary.items():
        row = f"{a:6s}"
        for c in cats:
            e = d["categories"].get(c)
            cell = "-" if not e or e["eff"] is None else f"{100*e['eff']:.1f}+-{100*e['err']:.1f} [{e['n']}]"
            row += f"{cell:>24s}"
        t = d["tc"]
        row += f"  {t['fakes_per_tc']:8.3f} {t['dups_per_tc']:8.3f} {t['cands_per_tc']:9.3f}"
        lines.append(row)
    return "\n".join(lines)
