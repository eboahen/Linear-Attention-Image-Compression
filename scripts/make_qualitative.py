#!/usr/bin/env python
"""Qualitative figure: original vs control vs linear variants, zoomed on the most detailed region.

Needs the decoded PNGs written by run_experiments.py (WORKDIR/recon/<variant>_s<seed>/<image>.png).

  python scripts/make_qualitative.py --kodak kodak --workdir /content/drive/MyDrive/LIC_TCM_project/runs \\
      --images kodim23 kodim15 kodim01 --seed 42 --out figures/fig_qualitative
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

COLS = [("Original", None), ("Swin control", "control"), ("Linear-EM", "linear_entropy"),
        ("Linear-ED", "linear_transforms")]


def psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def detail_box(img, size):
    """Top-left corner of the size x size window with the largest gradient energy (a detailed region)."""
    g = np.asarray(Image.fromarray(img).convert("L"), dtype=float)
    gy, gx = np.gradient(g)
    e = np.hypot(gx, gy)
    step = max(size // 4, 1)
    best, pos = -1.0, (0, 0)
    for y in range(0, g.shape[0] - size + 1, step):
        for x in range(0, g.shape[1] - size + 1, step):
            s = e[y:y + size, x:x + size].sum()
            if s > best:
                best, pos = s, (x, y)
    return pos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kodak", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--images", nargs="+", default=["kodim23", "kodim15", "kodim01"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=96, help="crop size in pixels")
    ap.add_argument("--out", default="figures/fig_qualitative")
    args = ap.parse_args()

    fig, axes = plt.subplots(len(args.images), len(COLS), figsize=(6.8, 1.75 * len(args.images)), squeeze=False)
    for r, name in enumerate(args.images):
        orig = np.asarray(Image.open(next(Path(args.kodak).glob(name + ".*"))).convert("RGB"))
        x0, y0 = detail_box(orig, args.size)
        for c, (title, variant) in enumerate(COLS):
            ax = axes[r][c]
            if variant is None:
                img, label = orig, ""
            else:
                img = np.asarray(Image.open(Path(args.workdir) / "recon" / f"{variant}_s{args.seed}" / f"{name}.png").convert("RGB"))
                label = f"{psnr(orig, img):.2f} dB"
            ax.imshow(img[y0:y0 + args.size, x0:x0 + args.size], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=7)
            ax.set_xlabel(label or name, fontsize=6.5)
    fig.tight_layout(pad=0.4)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out + ".pdf"); fig.savefig(args.out + ".png", dpi=200)
    print("wrote", args.out + ".pdf")


if __name__ == "__main__":
    main()
