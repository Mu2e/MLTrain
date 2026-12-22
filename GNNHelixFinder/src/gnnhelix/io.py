"""Reading ``GNNHelixDump`` ntuples and iterating per-time-cluster samples.

The ntuple has one TTree entry (``gnnhelix/events``) per event with jagged ``h_*`` (hits), ``tc_*``
(time clusters), ``mc_*`` (particles), ``ah_*`` (APR helices) and ``ch_*`` (CPR helices) blocks.
:func:`iter_samples` yields one :class:`TCSample` per time cluster: the hits of the cluster
(plus, optionally, hits within +-``extra_dt`` ns of the cluster ``t0`` that belong to no cluster),
the full particle block of the event, and the APR / CPR helices of the event.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Union

import awkward as ak
import numpy as np
import uproot

TREE_PATH = "gnnhelix/events"
PREFIXES = ("h_", "tc_", "mc_", "ah_", "ch_")
EVENT_SCALARS = ("run", "subrun", "event", "nhit", "ntc", "npart", "napr", "ncpr",
                 "hasTC", "hasApr", "hasCpr")


def expand_files(files: Union[str, Sequence[str]]) -> List[str]:
    """Expand a path / glob / list of those into a sorted list of existing files."""
    if isinstance(files, str):
        files = [files]
    out: List[str] = []
    for f in files:
        g = sorted(glob.glob(f))
        out.extend(g if g else [f])
    return out


@dataclass
class TCSample:
    """One time cluster of one event.

    ``hits`` maps schema names (``h_x`` ...) to arrays over the selected hits; ``in_tc`` marks hits
    with ``h_tc == tc`` (the rest are extra window hits); ``hit_index`` is the index into the
    event hit block. ``parts``, ``apr`` and ``cpr`` hold the whole-event ``mc_*`` / ``ah_*`` /
    ``ch_*`` arrays (``h_mcp`` and ``ah_mcp`` index into ``parts``).
    """
    run: int
    subrun: int
    event: int
    tc: int
    tc_info: Dict[str, float]
    hits: Dict[str, np.ndarray]
    in_tc: np.ndarray
    hit_index: np.ndarray
    parts: Dict[str, np.ndarray]
    apr: Dict[str, np.ndarray]
    cpr: Dict[str, np.ndarray]
    trig: Dict[str, int] = field(default_factory=dict)

    @property
    def nhits(self) -> int:
        return len(self.hit_index)

    @property
    def t0(self) -> float:
        return float(self.tc_info["tc_t0"])


def _group_offsets(chunk, names):
    """Return {prefix: (offsets, {name: flat numpy})} for the jagged branches in ``chunk``."""
    groups = {}
    for pre in PREFIXES:
        mine = [n for n in names if n.startswith(pre)]
        if not mine:
            continue
        offs = None
        flat = {}
        for n in mine:
            a = chunk[n]
            if offs is None:
                counts = ak.to_numpy(ak.num(a, axis=1))
                offs = np.concatenate([[0], np.cumsum(counts)])
            flat[n] = ak.to_numpy(ak.flatten(a, axis=1))
        groups[pre] = (offs, flat)
    return groups


def iter_samples(files: Union[str, Sequence[str]], tree: str = TREE_PATH, step_size: int = 200,
                 extra_dt: Optional[float] = None, min_hits: int = 1,
                 max_events: Optional[int] = None, with_extra_only_tc: bool = True
                 ) -> Iterator[TCSample]:
    """Iterate over time-cluster samples of one or more ntuples.

    Parameters
    ----------
    files : path, glob, or list of them.
    extra_dt : if not None, also include hits with ``h_tc == -1`` and ``|h_t - tc_t0| < extra_dt``.
    min_hits : skip time clusters with fewer selected hits.
    max_events : stop after this many events (over all files).
    """
    nev = 0
    for fn in expand_files(files):
        with uproot.open(fn) as f:
            t = f[tree]
            keys = set(t.keys())
            names = [k for k in keys if k.startswith(PREFIXES)]
            scal = [k for k in EVENT_SCALARS if k in keys]
            trigs = sorted(k for k in keys if k.startswith("trig_"))
            for chunk in t.iterate(names + scal + trigs, step_size=step_size, library="ak"):
                groups = _group_offsets(chunk, names)
                n = len(chunk[scal[0]]) if scal else len(groups["h_"][0]) - 1
                sc = {k: ak.to_numpy(chunk[k]) for k in scal + trigs}
                for i in range(n):
                    if max_events is not None and nev >= max_events:
                        return
                    nev += 1
                    ev = {}
                    for pre, (offs, flat) in groups.items():
                        a, b = offs[i], offs[i + 1]
                        ev[pre] = {k: v[a:b] for k, v in flat.items()}
                    h, tcs = ev.get("h_", {}), ev.get("tc_", {})
                    if not h or "tc_t0" not in tcs:
                        continue
                    ntc = len(tcs["tc_t0"])
                    trig = {k[5:]: int(sc[k][i]) for k in trigs}
                    for k in range(ntc):
                        sel = h["h_tc"] == k
                        in_tc = sel
                        if extra_dt is not None:
                            ex = (h["h_tc"] < 0) & (np.abs(h["h_t"] - tcs["tc_t0"][k]) < extra_dt)
                            sel = sel | ex
                        idx = np.nonzero(sel)[0]
                        if len(idx) < min_hits:
                            continue
                        yield TCSample(
                            run=int(sc["run"][i]) if "run" in sc else 0,
                            subrun=int(sc["subrun"][i]) if "subrun" in sc else 0,
                            event=int(sc["event"][i]) if "event" in sc else nev,
                            tc=k,
                            tc_info={kk: float(vv[k]) for kk, vv in tcs.items()},
                            hits={kk: vv[idx] for kk, vv in h.items()},
                            in_tc=in_tc[idx],
                            hit_index=idx,
                            parts=ev.get("mc_", {}), apr=ev.get("ah_", {}), cpr=ev.get("ch_", {}),
                            trig=trig)
