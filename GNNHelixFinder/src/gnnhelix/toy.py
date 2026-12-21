"""Toy event generator writing a small ROOT file with the exact ``GNNHelixDump`` schema.

Physics (very rough, detector coordinates, mm / ns / MeV/c, Bz = 1 T):
  * 36 planes spaced 87 mm in z (centered), 2 faces per plane (+-6 mm), hits only where
    380 < r < 700 mm; wires are tangential in every panel (6 panels / plane).
  * target e-/e+ helices from the stopping target region (p flat 70-110 MeV/c, cos(theta) in 0.45-0.85),
    nearly straight cosmic mu tracks (p 1-5 GeV/c, up or down), low-momentum delta-like e- that curl
    up in a few planes, pileup noise hits inside / outside the time clusters.
  * TCs are time windows; ~92 % of the hits inside a window get ``h_tc``.
  * APR / CPR helices are *emulated* from truth (smeared parameters, random hit loss and a few extra
    hits, occasional fakes) just to exercise the metrics code; they carry no information about
    real finder performance.
Conventions: ``lambda = dz/dphi`` (phi about the circle center, counterclockwise positive), so
e- (q=-1) with pz>0 has lambda>0 and e+ lambda<0; ``mc_d0 = |center| - R``.
"""
from __future__ import annotations

from typing import Dict, List

import awkward as ak
import numpy as np

CB = 0.299792458
NPLANE, DZPL, FACE_DZ = 36, 87.0, 12.0
RMIN, RMAX = 380.0, 700.0
Z_TARGET = -3900.0
TRIG_PATHS = ("apr_TrkDe_80m70p", "cpr_TrkDe_80m70p", "apr_TrkUe_80m70p", "cpr_HlxDe_50", "apr_Hlx_50")

FLOAT_H = ["h_x", "h_y", "h_z", "h_t", "h_tcorr", "h_edep", "h_ures", "h_vres", "h_tres", "h_wdist",
           "h_ux", "h_uy", "h_qual", "h_mcfrac", "h_mct", "h_mcpx", "h_mcpy", "h_mcpz"]
INT_H = ["h_nsh", "h_plane", "h_panel", "h_face", "h_layer", "h_straw", "h_tc", "h_mcp"]
UINT_H = ["h_flag", "h_apr", "h_cpr"]
FLOAT_TC = ["tc_t0", "tc_t0err", "tc_caloE", "tc_calot", "tc_x", "tc_y", "tc_z"]
INT_TC = ["tc_nch", "tc_nsh", "tc_hascalo"]
FLOAT_MC = ["mc_ox", "mc_oy", "mc_oz", "mc_ot", "mc_p", "mc_pt", "mc_pz", "mc_t0", "mc_x0", "mc_y0",
            "mc_z0", "mc_R", "mc_xc", "mc_yc", "mc_lambda", "mc_lamr", "mc_d0", "mc_phi0", "mc_plast"]
INT_MC = ["mc_key", "mc_pdg", "mc_proc", "mc_primary", "mc_parentpdg", "mc_target", "mc_nsd",
          "mc_nch", "mc_ntc", "mc_tc", "mc_q"]
FLOAT_HEL = ["R", "xc", "yc", "lambda", "fz0", "t0", "chi2xy", "chi2zphi"]
INT_HEL = ["nch", "nsh", "tc", "mcp", "nshmc"]


class Particle:
    """A helix with truth bookkeeping."""

    def __init__(self, kind, q, p, cos, x0, y0, z0, psi, t_start, pdg, target, primary, parentpdg,
                 length=None, key=0):
        self.kind, self.q, self.p, self.cos = kind, q, p, cos
        self.x0, self.y0, self.z0, self.psi, self.t_start = x0, y0, z0, psi, t_start
        self.pdg, self.target, self.primary, self.parentpdg = pdg, target, primary, parentpdg
        self.length, self.key = length, key
        self.pz = p * cos
        self.pt = p * np.sqrt(1 - cos ** 2)
        self.R = self.pt / CB
        s = -q
        self.lam = -q * self.pz / CB
        self.phi0 = psi - s * np.pi / 2
        self.xc = x0 - self.R * np.cos(self.phi0)
        self.yc = y0 - self.R * np.sin(self.phi0)

    def hits(self, rng, eff=0.92):
        """Return dict of arrays for the hits on the planes (ordered by plane, face)."""
        pl = np.repeat(np.arange(NPLANE), 2)
        fc = np.tile([0, 1], NPLANE)
        z = (pl - (NPLANE - 1) / 2.0) * DZPL + (fc - 0.5) * FACE_DZ
        dz = z - self.z0
        m = np.ones_like(z, bool)
        if self.kind == "target":
            m &= dz > 0
        if self.length is not None:
            m &= (np.abs(dz) < self.length) & (dz * self.pz >= 0)
        phi = self.phi0 + dz / self.lam
        x = self.xc + self.R * np.cos(phi)
        y = self.yc + self.R * np.sin(phi)
        r = np.hypot(x, y)
        m &= (r > RMIN) & (r < RMAX) & (rng.random(len(z)) < eff)
        s3 = np.abs(dz) * self.p / max(abs(self.pz), 1e-6)
        t = self.t_start + s3 / 299.792458
        pxh = self.pt * -np.sin(phi) * (-self.q) * -1  # direction of motion (sense s=-q): tangent = s*(-sin, cos)
        sgn = -self.q
        pxh = self.pt * sgn * (-np.sin(phi))
        pyh = self.pt * sgn * np.cos(phi)
        return dict(plane=pl[m], face=fc[m], z=z[m], x=x[m], y=y[m], t=t[m], px=pxh[m], py=pyh[m],
                    pz=np.full(m.sum(), self.pz))


def _hit_block(rng, plane, face, z, x, y, t, noise: bool):
    """Detector-like per-hit quantities from true positions."""
    n = len(z)
    phi = np.arctan2(y, x)
    panel = np.floor(((phi % (2 * np.pi)) / (2 * np.pi)) * 6).astype(int) % 6
    alpha = (panel + 0.5) * np.pi / 3
    ux, uy = -np.sin(alpha), np.cos(alpha)
    ures, vres = np.full(n, 20.0), np.full(n, 3.0)
    xm = x + ux * rng.normal(0, ures) + (-uy) * rng.normal(0, vres)
    ym = y + uy * rng.normal(0, ures) + ux * rng.normal(0, vres)
    tm = t + rng.normal(0, 2.0, n)
    edep = rng.gamma(3.0, (0.0035 if noise else 0.0020) / 3.0, n)
    pbkg = 0.35 if noise else 0.03
    flag = (1 << 1) | (rng.random(n) < pbkg).astype(np.uint32) * (1 << 6)
    return dict(h_x=xm, h_y=ym, h_z=z, h_t=tm, h_tcorr=tm - 1.0, h_edep=edep, h_ures=ures, h_vres=vres,
                h_tres=np.full(n, 2.0), h_wdist=rng.uniform(-300, 300, n), h_ux=ux, h_uy=uy,
                h_qual=rng.uniform(0.3, 1.0, n), h_nsh=np.where(rng.random(n) < 0.8, 1, 2),
                h_plane=plane, h_panel=panel, h_face=face, h_layer=rng.integers(0, 2, n),
                h_straw=rng.integers(0, 96, n), h_flag=flag.astype(np.uint32))


def _noise_hits(rng, n, tlo, thi):
    plane = rng.integers(0, NPLANE, n)
    face = rng.integers(0, 2, n)
    z = (plane - (NPLANE - 1) / 2.0) * DZPL + (face - 0.5) * FACE_DZ
    phi = rng.uniform(-np.pi, np.pi, n)
    r = np.sqrt(rng.uniform(RMIN ** 2, RMAX ** 2, n))
    return _hit_block(rng, plane, face, z, r * np.cos(phi), r * np.sin(phi), rng.uniform(tlo, thi, n), True)


def _target_particle(rng, t_cross, q=None):
    q = rng.choice([-1, 1]) if q is None else q
    p = rng.uniform(70, 110)
    cos = rng.uniform(0.45, 0.85)
    r0, a0 = rng.uniform(0, 20), rng.uniform(-np.pi, np.pi)
    psi = rng.uniform(-np.pi, np.pi)
    z0 = Z_TARGET + rng.uniform(-300, 300)
    s3 = (-1500 - z0) / cos
    return Particle("target", q, p, cos, r0 * np.cos(a0), r0 * np.sin(a0), z0, psi,
                    t_cross - s3 / 299.792458, 11 * (-q), 1, 1, 0)


def _cosmic_particle(rng, t_cross):
    q = rng.choice([-1, 1])
    p = rng.uniform(1000, 5000)
    cos = rng.choice([-1, 1]) * rng.uniform(0.92, 0.995)
    r0, a0 = rng.uniform(430, 640), rng.uniform(-np.pi, np.pi)
    return Particle("cosmic", q, p, cos, r0 * np.cos(a0), r0 * np.sin(a0), 0.0, rng.uniform(-np.pi, np.pi),
                    t_cross, 13 * (-q), 0, 1, 0)


def _delta_particle(rng, t_cross):
    q = rng.choice([-1, 1])
    p = rng.uniform(5, 25)
    cos = rng.uniform(-0.9, 0.9)
    r0, a0 = rng.uniform(RMIN, RMAX), rng.uniform(-np.pi, np.pi)
    z0 = rng.uniform(-1400, 1400)
    return Particle("delta", q, p, cos, r0 * np.cos(a0), r0 * np.sin(a0), z0, rng.uniform(-np.pi, np.pi),
                    t_cross, 11 * (-q), 0, 0, 13, length=rng.uniform(150, 500))


def generate_events(n_events: int, seed: int = 1, noise_per_tc: float = 50.0,
                    noise_out: float = 60.0) -> Dict[str, object]:
    """Generate ``n_events`` toy events; returns a dict branch name -> numpy / awkward array."""
    rng = np.random.default_rng(seed)
    ev_cols: Dict[str, list] = {k: [] for k in FLOAT_H + INT_H + UINT_H + FLOAT_TC + INT_TC + FLOAT_MC + INT_MC}
    for pre in ("ah_", "ch_"):
        for k in FLOAT_HEL + INT_HEL:
            ev_cols[pre + k] = []
    scal = {k: [] for k in ("run", "subrun", "event", "nhit", "ntc", "npart", "napr", "ncpr")}
    trig = {f"trig_{p}": [] for p in TRIG_PATHS}

    for iev in range(n_events):
        ntc = int(rng.integers(1, 4))
        parts: List[Particle] = []
        hit_lists = []   # (hitdict, particle index or -1, tc k or -1)
        tc_t0s = [250.0 + 400.0 * k + rng.uniform(-50, 50) for k in range(ntc)]
        tc_of_part = []
        for k, t0 in enumerate(tc_t0s):
            u = rng.random()
            plist = []
            if u < 0.30:
                plist.append(_target_particle(rng, t0, -1))
            elif u < 0.60:
                plist.append(_target_particle(rng, t0, +1))
            elif u < 0.75:
                plist.append(_cosmic_particle(rng, t0))
            if plist and rng.random() < 0.15:
                plist.append(_target_particle(rng, t0 + rng.uniform(-10, 10)))
            for _ in range(int(rng.integers(1, 4)) if rng.random() < 0.5 else 0):
                plist.append(_delta_particle(rng, t0 + rng.uniform(-20, 20)))
            for pp in plist:
                pp.key = len(parts)
                parts.append(pp)
                tc_of_part.append(k)
        # hits
        H = {k: [] for k in FLOAT_H + INT_H + UINT_H}
        hk_extra = {"truth_t": []}
        pidx_list, tc_list = [], []

        def add(block, mcp, tc, mct=None, p3=None, frac=None):
            n = len(block["h_x"])
            for kk, v in block.items():
                H[kk].append(np.asarray(v))
            pidx_list.append(np.full(n, mcp))
            tc_list.append(tc)
            H["h_mcfrac"].append(np.full(n, 1.0 if mcp >= 0 else 0.0))
            H["h_mct"].append(mct if mct is not None else np.zeros(n))
            for j, kk in enumerate(("h_mcpx", "h_mcpy", "h_mcpz")):
                H[kk].append(p3[j] if p3 is not None else np.zeros(n))
        for pp in parts:
            h = pp.hits(rng)
            if len(h["z"]) == 0:
                continue
            blk = _hit_block(rng, h["plane"], h["face"], h["z"], h["x"], h["y"], h["t"], False)
            add(blk, pp.key, None, mct=h["t"], p3=(h["px"], h["py"], h["pz"]))
        for k, t0 in enumerate(tc_t0s):
            nn = rng.poisson(noise_per_tc)
            add(_noise_hits(rng, nn, t0 - 45, t0 + 45), -1, None)
        add(_noise_hits(rng, rng.poisson(noise_out), 0, 1600), -1, None)

        cat = lambda key: (np.concatenate(H[key]) if H[key] else np.zeros(0))
        hc = {k: cat(k) for k in H if H[k]}
        mcp = np.concatenate(pidx_list) if pidx_list else np.zeros(0, int)
        nh = len(mcp)
        # shuffle hits (real hits are not ordered by particle)
        perm = rng.permutation(nh)
        hc = {k: v[perm] for k, v in hc.items()}
        mcp = mcp[perm]
        # time clusters: tc_t0 from the main particle's hits if any, else nominal
        h_tc = np.full(nh, -1)
        tc_t0 = []
        for k, t0 in enumerate(tc_t0s):
            main = [pp.key for pp in parts if tc_of_part[pp.key] == k and pp.kind != "delta"]
            ts = hc["h_t"][np.isin(mcp, main)] if main else np.zeros(0)
            tc_t0.append(float(np.mean(ts)) if len(ts) else t0)
        for k, t0 in enumerate(tc_t0):
            near = np.abs(hc["h_t"] - t0) < 40.0
            p_in = np.where(mcp >= 0, 0.92, 0.7)
            h_tc = np.where((h_tc < 0) & near & (rng.random(nh) < p_in), k, h_tc)
        hc["h_tc"], hc["h_mcp"] = h_tc.astype(np.int32), mcp.astype(np.int32)

        # emulated APR / CPR helices
        hel = {"ah_": [], "ch_": []}
        hbits = {"ah_": np.zeros(nh, np.uint32), "ch_": np.zeros(nh, np.uint32)}
        for pre, prob in (("ah_", 0.8), ("ch_", 0.5)):
            for pp in parts:
                if pp.kind != "target" or rng.random() > prob:
                    continue
                k = tc_of_part[pp.key]
                own = np.nonzero((mcp == pp.key) & (h_tc == k) & (rng.random(nh) < 0.9))[0]
                if len(own) < 5 or len(hel[pre]) >= 31:
                    continue
                extra = np.nonzero((mcp < 0) & (h_tc == k))[0]
                extra = rng.permutation(extra)[:3]
                sel = np.concatenate([own, extra])
                i = len(hel[pre])
                hbits[pre][sel] |= np.uint32(1 << i)
                hel[pre].append(dict(R=pp.R * (1 + rng.normal(0, 0.03)), xc=pp.xc + rng.normal(0, 8),
                                     yc=pp.yc + rng.normal(0, 8), lam=pp.lam * (1 + rng.normal(0, 0.06)),
                                     fz0=pp.phi0 - pp.z0 / pp.lam, t0=tc_t0[k], chi2xy=1.0, chi2zphi=1.0,
                                     nch=len(sel), nsh=len(sel), tc=k if pre == "ah_" else -1,
                                     mcp=pp.key, nshmc=len(own)))
            for k in range(ntc):   # occasional fake from noise hits
                if rng.random() < (0.10 if pre == "ah_" else 0.05) and len(hel[pre]) < 31:
                    cand = np.nonzero((mcp < 0) & (h_tc == k))[0]
                    if len(cand) >= 12:
                        sel = rng.permutation(cand)[:12]
                        i = len(hel[pre])
                        hbits[pre][sel] |= np.uint32(1 << i)
                        hel[pre].append(dict(R=rng.uniform(150, 400), xc=rng.uniform(-300, 300), yc=rng.uniform(-300, 300),
                                             lam=rng.uniform(100, 400), fz0=0.0, t0=tc_t0[k], chi2xy=5.0, chi2zphi=5.0,
                                             nch=12, nsh=12, tc=k if pre == "ah_" else -1, mcp=-1, nshmc=0))
        hc["h_apr"], hc["h_cpr"] = hbits["ah_"], hbits["ch_"]

        # particle block
        for kk in FLOAT_H + INT_H + UINT_H:
            ev_cols[kk].append(hc[kk].astype(np.float32 if kk in FLOAT_H else (np.uint32 if kk in UINT_H else np.int32)))
        npart = len(parts)
        nch = np.array([(mcp == i).sum() for i in range(npart)], int)
        mtc = np.full(npart, -1)
        ntcp = np.zeros(npart, int)
        for i in range(npart):
            if nch[i]:
                c = np.bincount(h_tc[(mcp == i) & (h_tc >= 0)], minlength=ntc) if ((mcp == i) & (h_tc >= 0)).any() else np.zeros(ntc, int)
                if c.sum():
                    mtc[i], ntcp[i] = int(np.argmax(c)), int(c.max())
        first = [np.nonzero(mcp == i)[0] for i in range(npart)]
        mcd = {k: [] for k in FLOAT_MC + INT_MC}
        for i, pp in enumerate(parts):
            f = first[i]
            j = f[np.argmin(hc["h_z"][f])] if len(f) else None
            row = dict(mc_ox=pp.x0, mc_oy=pp.y0, mc_oz=pp.z0, mc_ot=pp.t_start, mc_p=pp.p, mc_pt=pp.pt,
                       mc_pz=pp.pz, mc_t0=hc["h_mct"][j] if j is not None else 0.0,
                       mc_x0=pp.x0, mc_y0=pp.y0, mc_z0=pp.z0, mc_R=pp.R, mc_xc=pp.xc, mc_yc=pp.yc,
                       mc_lambda=pp.lam, mc_lamr=pp.lam, mc_d0=np.hypot(pp.xc, pp.yc) - pp.R, mc_phi0=pp.phi0,
                       mc_plast=pp.p * 0.98, mc_key=pp.key, mc_pdg=pp.pdg, mc_proc=0, mc_primary=pp.primary,
                       mc_parentpdg=pp.parentpdg, mc_target=pp.target, mc_nsd=int(nch[i]), mc_nch=int(nch[i]),
                       mc_ntc=int(ntcp[i]), mc_tc=int(mtc[i]), mc_q=pp.q)
            for k, v in row.items():
                mcd[k].append(v)
        for k in FLOAT_MC:
            ev_cols[k].append(np.array(mcd[k], np.float32))
        for k in INT_MC:
            ev_cols[k].append(np.array(mcd[k], np.int32))
        # tc block
        tcd = {k: [] for k in FLOAT_TC + INT_TC}
        for k in range(ntc):
            sel = h_tc == k
            tcd["tc_t0"].append(tc_t0[k]); tcd["tc_t0err"].append(3.0)
            tcd["tc_caloE"].append(0.0); tcd["tc_calot"].append(0.0)
            tcd["tc_x"].append(float(hc["h_x"][sel].mean()) if sel.any() else 0.0)
            tcd["tc_y"].append(float(hc["h_y"][sel].mean()) if sel.any() else 0.0)
            tcd["tc_z"].append(float(hc["h_z"][sel].mean()) if sel.any() else 0.0)
            tcd["tc_nch"].append(int(sel.sum())); tcd["tc_nsh"].append(int(hc["h_nsh"][sel].sum()))
            tcd["tc_hascalo"].append(0)
        for k in FLOAT_TC:
            ev_cols[k].append(np.array(tcd[k], np.float32))
        for k in INT_TC:
            ev_cols[k].append(np.array(tcd[k], np.int32))
        # helices
        for pre in ("ah_", "ch_"):
            for k in FLOAT_HEL:
                key = {"lambda": "lam"}.get(k, k)
                ev_cols[pre + k].append(np.array([h[key] for h in hel[pre]], np.float32))
            for k in INT_HEL:
                ev_cols[pre + k].append(np.array([h[k] for h in hel[pre]], np.int32))
        scal["run"].append(1); scal["subrun"].append(0); scal["event"].append(iev)
        scal["nhit"].append(nh); scal["ntc"].append(ntc); scal["npart"].append(npart)
        scal["napr"].append(len(hel["ah_"])); scal["ncpr"].append(len(hel["ch_"]))
        for p in TRIG_PATHS:
            trig[f"trig_{p}"].append(int(len(hel["ah_" if p.startswith("apr") else "ch_"]) > 0))

    out: Dict[str, object] = {}
    for k, v in scal.items():
        out[k] = np.array(v, np.int32)
    for k, v in trig.items():
        out[k] = np.array(v, np.int32)
    out["hasTC"] = np.ones(n_events, bool)
    out["hasApr"] = np.ones(n_events, bool)
    out["hasCpr"] = np.ones(n_events, bool)
    dt = {**{k: np.float32 for k in FLOAT_H + FLOAT_TC + FLOAT_MC}, **{k: np.int32 for k in INT_H + INT_TC + INT_MC},
          **{k: np.uint32 for k in UINT_H}}
    for pre in ("ah_", "ch_"):
        dt.update({pre + k: np.float32 for k in FLOAT_HEL})
        dt.update({pre + k: np.int32 for k in INT_HEL})
    for k, lst in ev_cols.items():
        counts = np.array([len(a) for a in lst])
        flat = np.concatenate(lst).astype(dt[k]) if counts.sum() else np.zeros(0, dt[k])
        out[k] = ak.unflatten(flat, counts)
    return out


def write_toy(path: str, n_events: int = 500, seed: int = 1, **kw) -> str:
    """Write a toy ntuple (TTree ``gnnhelix/events``) and return the path."""
    import uproot
    data = generate_events(n_events, seed, **kw)
    with uproot.recreate(path) as f:
        f["gnnhelix/events"] = data
    return path
