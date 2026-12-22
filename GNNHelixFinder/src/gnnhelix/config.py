"""YAML recipe files: values become the argparse defaults of the scripts (command line wins)."""
from __future__ import annotations

import argparse
from typing import Optional, Sequence


def parse_with_config(ap: argparse.ArgumentParser, section: str, argv: Optional[Sequence[str]] = None):
    """Parse ``argv``; if ``--config FILE`` is given, the ``section`` mapping of that YAML file
    (option names with '-' or '_') supplies the defaults, explicit command-line options override it."""
    ap.add_argument("--config", default=None,
                    help=f"YAML recipe (e.g. configs/deployed_h32i4.yaml); its '{section}' section sets option defaults")
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        import yaml
        with open(pre.config) as f:
            sec = (yaml.safe_load(f) or {}).get(section, {}) or {}
        known = {a.dest for a in ap._actions}
        defaults = {}
        for k, v in sec.items():
            dest = k.replace("-", "_")
            if dest not in known:
                ap.error(f"{pre.config}: unknown option '{k}' in section '{section}'")
            defaults[dest] = v
        ap.set_defaults(**defaults)
    return ap.parse_args(argv)
