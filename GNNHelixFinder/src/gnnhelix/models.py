"""Plain-torch Interaction Network edge classifier (with an auxiliary node head).

Everything works on concatenated graphs: ``edge_index`` holds node indices into the concatenated
node array (use :func:`collate`). No torch_geometric needed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import os

import numpy as np
import torch
from torch import nn


def mlp(n_in: int, hidden: int, n_out: int, n_layers: int = 2, layernorm: bool = True,
        out_act: bool = False) -> nn.Sequential:
    """MLP with ``n_layers`` linear layers (ReLU, optional LayerNorm on the output of hidden layers)."""
    layers: List[nn.Module] = []
    d = n_in
    for k in range(n_layers):
        last = k == n_layers - 1
        o = n_out if last else hidden
        layers.append(nn.Linear(d, o))
        if not last or out_act:
            if layernorm:
                layers.append(nn.LayerNorm(o))
            layers.append(nn.ReLU())
        d = o
    return nn.Sequential(*layers)


def scatter_sum(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Sum rows of ``src`` into ``n`` bins given by ``index``."""
    out = torch.zeros(n, src.shape[1], dtype=src.dtype, device=src.device)
    return out.index_add(0, index, src)


class InteractionNetwork(nn.Module):
    """Exa.TrkX-style interaction network edge classifier with an auxiliary node head.

    node/edge encoders -> ``n_iter`` x [edge update from (h_i, h_j, e) ; sum edge messages over both
    end nodes ; node update from (h, agg)] with residual connections -> edge head on
    (h_i, h_j, e) and a node head on h. Returns (edge_logits (E,), node_logits (N,)).
    """

    def __init__(self, n_node: int, n_edge: int, hidden: int = 32, n_iter: int = 4,
                 layers: int = 2, layernorm: bool = True, **_):
        super().__init__()
        self.hidden, self.n_iter = hidden, n_iter
        self.node_enc = mlp(n_node, hidden, hidden, layers, layernorm, out_act=True)
        self.edge_enc = mlp(n_edge, hidden, hidden, layers, layernorm, out_act=True)
        self.edge_up = nn.ModuleList(mlp(3 * hidden, hidden, hidden, layers, layernorm)
                                     for _ in range(n_iter))
        self.node_up = nn.ModuleList(mlp(3 * hidden, hidden, hidden, layers, layernorm)
                                     for _ in range(n_iter))
        self.edge_head = mlp(3 * hidden, hidden, 1, layers, False)
        self.node_head = mlp(hidden, hidden, 1, layers, False)
        self.cfg = dict(kind="in", n_node=n_node, n_edge=n_edge, hidden=hidden, n_iter=n_iter,
                        layers=layers, layernorm=layernorm)

    def forward(self, x, edge_index, edge_attr):
        n = x.shape[0]
        src, dst = edge_index[0], edge_index[1]
        h = self.node_enc(x)
        e = self.edge_enc(edge_attr)
        for k in range(self.n_iter):
            e = e + self.edge_up[k](torch.cat([h[src], h[dst], e], dim=1))
            # messages go to both end nodes (undirected graph, oriented edges)
            a_dst = scatter_sum(e, dst, n)
            a_src = scatter_sum(e, src, n)
            h = h + self.node_up[k](torch.cat([h, a_src, a_dst], dim=1))
        edge_logit = self.edge_head(torch.cat([h[src], h[dst], e], dim=1)).squeeze(-1)
        node_logit = self.node_head(h).squeeze(-1)
        return edge_logit, node_logit


def build_model(cfg: Dict) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    return {"in": InteractionNetwork}[kind](**cfg)


def collate(graphs: Sequence[Dict[str, np.ndarray]], device="cpu") -> Dict[str, torch.Tensor]:
    """Concatenate graphs (dicts of numpy arrays, see ``Graph.to_dict``) into one batch.

    Edge indices are offset by the cumulative node count; ``batch`` gives the graph id of each
    node; ``ptr`` the node offsets. Labels are included when present in all graphs.
    """
    xs, eis, eas, ptr = [], [], [], [0]
    for g in graphs:
        xs.append(g["x"])
        eis.append(g["edge_index"] + ptr[-1])
        eas.append(g["edge_attr"])
        ptr.append(ptr[-1] + g["x"].shape[0])
    out = dict(x=torch.from_numpy(np.concatenate(xs)),
               edge_index=torch.from_numpy(np.concatenate(eis, axis=1)).long(),
               edge_attr=torch.from_numpy(np.concatenate(eas)),
               ptr=torch.tensor(ptr),
               batch=torch.repeat_interleave(torch.arange(len(graphs)),
                                             torch.diff(torch.tensor(ptr))))
    for k in ("y_node", "y_edge", "pnh"):
        if all(k in g and g[k] is not None for g in graphs):
            out[k] = torch.from_numpy(np.concatenate([g[k] for g in graphs]))
    return {k: v.to(device) for k, v in out.items()}


def save_checkpoint(path: str, model: nn.Module, graph_cfg: Dict, extra: Optional[Dict] = None):
    """Save weights + model config + graph config (needed to rebuild identical features).
    An existing file is removed first (dCache / pnfs refuses to overwrite in place)."""
    if os.path.exists(path):
        os.remove(path)
    torch.save(dict(state_dict=model.state_dict(), model_cfg=model.cfg, graph_cfg=graph_cfg,
                    extra=extra or {}), path)


def load_checkpoint(path: str):
    """Return (model in eval mode, graph_cfg dict, extra dict)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["model_cfg"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["graph_cfg"], ck.get("extra", {})
