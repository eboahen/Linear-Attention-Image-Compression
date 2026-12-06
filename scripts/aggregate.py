#!/usr/bin/env python
"""Aggregate the experiment grid: mean +- std over seeds, deltas vs the control, per-image analysis.

Reads  WORKDIR/eval/<variant>_s<seed>.csv  (one row each)  and  WORKDIR/eval/<variant>_s<seed>_per_image.csv.
Writes results/summary.json, results/summary.md and results/summary_tables.tex.

Because only one lambda is trained, a BD-rate curve cannot be fitted. Instead we report an *approximate local
BD-rate*: the variant's (bpp, PSNR) point is moved to the control's PSNR along the local rate-distortion slope of
the released TCM-Small curve (ln bpp vs PSNR around lambda=0.013), and compared with the control's bpp.
  equivalent bitrate change = (R_v / R_c) * exp(-s * (P_v - P_c)) - 1,   s = d ln(bpp) / d PSNR.

  python scripts/aggregate.py --workdir /content/drive/MyDrive/LIC_TCM_project/runs --kodak kodak
"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

LABEL = {"control": "Swin control (fine-tuned)", "linear_entropy": "Linear, entropy model (20 layers)",
         "linear_transforms": "Linear, transforms + hyperprior (18 layers)"}
ORDER = ["control", "linear_entropy", "linear_transforms"]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def local_slope(curve_csv, lam_index=3):
    rows = read_rows(curve_csv)
    pts = rows[max(lam_index - 1, 0):lam_index + 2]
    p = np.array([float(r["psnr"]) for r in pts])
    lr = np.log([float(r["bpp"]) for r in pts])
    return float(np.polyfit(p, lr, 1)[0])


def approx_bd(bpp_v, psnr_v, bpp_c, psnr_c, slope):
    return (bpp_v / bpp_c * math.exp(-slope * (psnr_v - psnr_c)) - 1.0) * 100.0


def mean_std(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else float("nan"))


def texture(path):
    """Mean gradient magnitude of the grayscale image: a simple measure of fine detail."""
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L"), dtype=float)
    gy, gx = np.gradient(g)
    return float(np.hypot(gx, gy).mean())


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--curve", default="results/tcm_n64_kodak.csv", help="released-model curve for the local slope")
    ap.add_argument("--kodak", default=None, help="Kodak folder (for the texture analysis)")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    ev = Path(args.workdir) / "eval"
    runs = defaultdict(dict)  # variant -> seed -> row
    for f in sorted(ev.glob("*_s*.csv")):
        m = re.match(r"(.+)_s(\d+)\.csv$", f.name)
        if m and not f.name.endswith("_per_image.csv"):
            runs[m.group(1)][int(m.group(2))] = read_rows(f)[0]
    if "control" not in runs:
        raise SystemExit("no control runs found")
    slope = local_slope(args.curve)
    summary = {"slope_dlnbpp_per_dB": slope, "variants": {}}
    seeds_c = runs["control"]

    for v in [v for v in ORDER if v in runs]:
        seeds = sorted(runs[v])
        vals = {k: [float(runs[v][s][k]) for s in seeds] for k in ("bpp", "psnr", "msssim_db")}
        entry = {"seeds": seeds, **{k: mean_std(x) for k, x in vals.items()}}
        paired = [s for s in seeds if s in seeds_c]
        if v != "control" and paired:
            d_psnr = [float(runs[v][s]["psnr"]) - float(seeds_c[s]["psnr"]) for s in paired]
            d_bpp = [100 * (float(runs[v][s]["bpp"]) / float(seeds_c[s]["bpp"]) - 1) for s in paired]
            bd = [approx_bd(float(runs[v][s]["bpp"]), float(runs[v][s]["psnr"]), float(seeds_c[s]["bpp"]),
                            float(seeds_c[s]["psnr"]), slope) for s in paired]
            entry.update(d_psnr=mean_std(d_psnr), d_bpp_pct=mean_std(d_bpp), approx_bd_rate_pct=mean_std(bd))
        summary["variants"][v] = entry

    # per-image analysis: delta PSNR vs control, averaged over seeds
    per = defaultdict(lambda: defaultdict(dict))  # variant -> image -> seed -> psnr
    for f in ev.glob("*_per_image.csv"):
        m = re.match(r"(.+)_s(\d+)_per_image\.csv$", f.name)
        for r in read_rows(f):
            per[m.group(1)][r["image"]][int(m.group(2))] = float(r["psnr"])
    analysis = {}
    for v in ("linear_entropy", "linear_transforms"):
        if v in per and "control" in per:
            deltas = {}
            for img, d in per[v].items():
                common = [s for s in d if s in per["control"][img]]
                if common:
                    deltas[img] = statistics.mean(d[s] - per["control"][img][s] for s in common)
            ordered = sorted(deltas.items(), key=lambda kv: kv[1])
            analysis[v] = {"worst": ordered[:5], "best": ordered[-3:], "n_images": len(deltas)}
            if args.kodak:
                tex = {img: texture(next(Path(args.kodak).glob(img + ".*"))) for img in deltas}
                imgs = sorted(deltas)
                analysis[v]["spearman_texture_vs_dpsnr"] = spearman([tex[i] for i in imgs], [deltas[i] for i in imgs])
                analysis[v]["texture"] = {i: tex[i] for i in imgs}
    summary["per_image"] = analysis

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=2)

    def pm(t, d=2):
        return f"{t[0]:.{d}f} $\\pm$ {t[1]:.{d}f}"

    md = [f"Local RD slope (released TCM-Small near lambda=0.013): {slope:.3f} ln(bpp) per dB\n",
          "| Variant | bpp | PSNR (dB) | MS-SSIM (dB) | dPSNR vs control | dbpp vs control (%) | approx. local BD-rate (%) |",
          "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lccccc}", r"\toprule",
           r"\textbf{Variant} & \textbf{bpp} & \textbf{PSNR (dB)} & \textbf{MS-SSIM (dB)} & \textbf{$\Delta$PSNR (dB)} & \textbf{Approx.\ local BD-rate (\%)} \\", r"\midrule"]
    for v, e in summary["variants"].items():
        f = lambda k, d=2: f"{e[k][0]:.{d}f} ± {e[k][1]:.{d}f}" if k in e else "--"
        md.append(f"| {LABEL[v]} | {f('bpp', 3)} | {f('psnr')} | {f('msssim_db')} | {f('d_psnr')} | {f('d_bpp_pct')} | {f('approx_bd_rate_pct')} |")
        tex.append(f"{LABEL[v]} & {pm(e['bpp'], 3)} & {pm(e['psnr'])} & {pm(e['msssim_db'])} & "
                   f"{pm(e['d_psnr']) if 'd_psnr' in e else '--'} & {pm(e['approx_bd_rate_pct']) if 'approx_bd_rate_pct' in e else '--'} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    for v, a in analysis.items():
        md.append(f"\n**{v}**: worst images (dPSNR): " + ", ".join(f"{i} {d:+.2f}" for i, d in a["worst"]) +
                  "; best: " + ", ".join(f"{i} {d:+.2f}" for i, d in a["best"]) +
                  (f"; Spearman(texture, dPSNR) = {a['spearman_texture_vs_dpsnr']:+.2f}" if "spearman_texture_vs_dpsnr" in a else ""))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary_tables.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
