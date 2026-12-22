#!/usr/bin/env python
"""Write small toy GNNHelixDump ntuples (exact schema, TTree gnnhelix/events) for testing the pipeline.

Example: make_toy.py --out /tmp/toy --nfiles 4 --nevents 400
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from gnnhelix.toy import write_toy  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--nfiles", type=int, default=4)
    ap.add_argument("--nevents", type=int, default=400, help="events per file")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise-per-tc", type=float, default=50.0, help="mean pileup hits per TC window")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.nfiles):
        p = os.path.join(a.out, f"toy_{i:03d}.root")
        write_toy(p, a.nevents, a.seed + i, noise_per_tc=a.noise_per_tc)
        print("wrote", p)


if __name__ == "__main__":
    main()
