#!/usr/bin/env python
"""Rate-distortion and latency-breakdown figures from files in results/.

  python scripts/make_figures.py --ours results/tcm_n64_kodak.csv --paper results/paper_small_kodak.csv \\
      --vtm results/vtm_results.json --latency results/latency.json --outdir figures
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bd_rate import load_curve  # noqa: E402

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})


def rd_figure(args, outdir):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if args.vtm:
        r, p = load_curve(args.vtm); ax.plot(r, p, "--s", color="#52514e", ms=3.5, lw=1, label="VTM-12.1 (intra)")
    if args.paper:
        r, p = load_curve(args.paper); ax.plot(r, p, ":o", color="#eb6834", mfc="none", ms=5, lw=1, label="TCM-Small (published)")
    r, p = load_curve(args.ours); ax.plot(r, p, "-o", color="#2a78d6", ms=3.5, lw=1.2, label="TCM-Small (ours)")
    ax.set_xlabel("Bitrate (bpp)"); ax.set_ylabel("PSNR (dB)")
    ax.grid(color="#e1e0d9", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(pad=0.4); fig.savefig(outdir / "fig_rd.pdf"); fig.savefig(outdir / "fig_rd.png", dpi=200)


def breakdown_figure(args, outdir):
    data = json.load(open(args.latency))["breakdown_s"]
    total = data.pop("total")
    items = sorted(data.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.barh([k for k, _ in items], [v for _, v in items],
            color=["#eb6834" if "SWAtten" in k else "#2a78d6" for k, _ in items], height=0.6)
    for y, (_, v) in enumerate(items):
        ax.text(v + 0.06, y, f"{v:.2f} s ({100 * v / total:.1f}%)", va="center", fontsize=7)
    ax.set_xlabel("CPU time per image (s)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4); fig.savefig(outdir / "fig_breakdown.pdf"); fig.savefig(outdir / "fig_breakdown.png", dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", required=True); ap.add_argument("--paper"); ap.add_argument("--vtm")
    ap.add_argument("--latency"); ap.add_argument("--outdir", default="figures")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    rd_figure(args, outdir)
    if args.latency:
        breakdown_figure(args, outdir)


if __name__ == "__main__":
    main()
