#!/usr/bin/env python
"""BD-rate between two rate-distortion curves (negative = bit savings of --test vs --ref).

Each curve is a CSV with columns bpp,psnr (e.g. results/tcm_n64_kodak.csv) or a CompressAI
benchmark JSON with results.bpp / results.psnr-rgb (e.g. results/vtm_results.json).

  python scripts/bd_rate.py --ref results/vtm_results.json --test results/tcm_n64_kodak.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linattn.metrics import bd_rate  # noqa: E402


def load_curve(path):
    path = Path(path)
    if path.suffix == ".json":
        res = json.load(open(path))["results"]
        return list(res["bpp"]), list(res["psnr-rgb"])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [float(r["bpp"]) for r in rows], [float(r["psnr"]) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()
    r_ref, p_ref = load_curve(args.ref)
    r_test, p_test = load_curve(args.test)
    print(f"BD-rate of {args.test} vs {args.ref}: {bd_rate(r_ref, p_ref, r_test, p_test):+.2f}%")


if __name__ == "__main__":
    main()
