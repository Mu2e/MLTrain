"""Truth definitions: trackable particles, categories, node and edge labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

CATEGORIES = ("target_e-", "target_e+", "cosmic_mu_down", "cosmic_mu_up",
              "cosmic_e_down", "cosmic_e_up", "other")
CAT_INDEX = {c: i for i, c in enumerate(CATEGORIES)}


@dataclass
class TruthConfig:
    """Thresholds of the trackable-particle definition (all configurable)."""
    pdgs: Tuple[int, ...] = (11, 13)      # |pdg| accepted
    min_hits: int = 10                    # combo hits in the time cluster
    min_p: float = 40.0                   # MeV/c at the first straw step (mc_p)
    min_mcfrac: float = 0.0               # per-hit minimum h_mcfrac for a hit to count
    count_in_tc_only: bool = True         # count hits with h_tc==tc (not the extra window hits)


def particle_categories(parts) -> np.ndarray:
    """Category index (into :data:`CATEGORIES`) for every particle of the event.

    - target_e-/e+ : e+- with ``mc_target==1`` and ``mc_primary==1``
    - cosmic_{mu,e}_{down,up}: mu+- (any), or e+- that is primary or has a muon parent, not
      starting in the target; ``down`` means ``mc_pz > 0``
    - other: everything else (delta rays, protons, pileup, secondaries)
    """
    n = len(parts["mc_pdg"]) if "mc_pdg" in parts else 0
    cat = np.full(n, CAT_INDEX["other"], dtype=np.int8)
    if n == 0:
        return cat
    pdg = parts["mc_pdg"]
    apdg = np.abs(pdg)
    tgt = parts["mc_target"] == 1
    prim = parts["mc_primary"] == 1
    down = parts["mc_pz"] > 0
    par_mu = np.abs(parts["mc_parentpdg"]) == 13 if "mc_parentpdg" in parts else np.zeros(n, bool)
    cat[tgt & prim & (pdg == 11)] = CAT_INDEX["target_e-"]
    cat[tgt & prim & (pdg == -11)] = CAT_INDEX["target_e+"]
    mu = (apdg == 13) & ~tgt
    e = (apdg == 11) & ~tgt & (prim | par_mu)
    cat[mu & down] = CAT_INDEX["cosmic_mu_down"]
    cat[mu & ~down] = CAT_INDEX["cosmic_mu_up"]
    cat[e & down] = CAT_INDEX["cosmic_e_down"]
    cat[e & ~down] = CAT_INDEX["cosmic_e_up"]
    return cat


@dataclass
class Truth:
    """Truth information of one sample."""
    category: np.ndarray      # (npart,) category index
    n_tc_hits: np.ndarray     # (npart,) counted hits in this TC
    trackable: np.ndarray     # (npart,) bool
    hit_pid: np.ndarray       # (nhit,) particle index if the hit is from a trackable particle else -1
    node_label: np.ndarray    # (nhit,) 0/1
    hit_mcp: np.ndarray       # (nhit,) raw majority particle index (-1 none)


def label_sample(sample, cfg: TruthConfig = TruthConfig()) -> Truth:
    """Compute :class:`Truth` for a :class:`~gnnhelix.io.TCSample`."""
    parts = sample.parts
    npart = len(parts.get("mc_pdg", []))
    h = sample.hits
    mcp = h["h_mcp"].astype(np.int64) if "h_mcp" in h else np.full(sample.nhits, -1)
    ok = (mcp >= 0) & (mcp < npart)
    if "h_mcfrac" in h and cfg.min_mcfrac > 0:
        ok &= h["h_mcfrac"] >= cfg.min_mcfrac
    mcp = np.where(ok, mcp, -1)
    cnt_mask = ok & (sample.in_tc if cfg.count_in_tc_only else True)
    nhit = np.bincount(mcp[cnt_mask], minlength=npart) if npart else np.zeros(0, int)
    cat = particle_categories(parts)
    if npart:
        trackable = (np.isin(np.abs(parts["mc_pdg"]), cfg.pdgs) & (nhit >= cfg.min_hits)
                     & (parts["mc_p"] > cfg.min_p))
    else:
        trackable = np.zeros(0, bool)
    pid = mcp.copy()
    m = pid >= 0
    keep = np.zeros(len(pid), bool)
    if npart:
        keep[m] = trackable[pid[m]]
    pid[~keep] = -1
    return Truth(category=cat, n_tc_hits=nhit, trackable=trackable, hit_pid=pid,
                 node_label=(pid >= 0).astype(np.float32), hit_mcp=mcp)


def edge_labels(hit_pid: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """1 if both end hits come from the same trackable particle."""
    if edge_index.shape[1] == 0:
        return np.zeros(0, np.float32)
    a, b = hit_pid[edge_index[0]], hit_pid[edge_index[1]]
    return ((a == b) & (a >= 0)).astype(np.float32)
