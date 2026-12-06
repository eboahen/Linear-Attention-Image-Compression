#!/usr/bin/env python
"""Evaluate TCM checkpoints on an image folder (e.g. Kodak) with a real bitstream.

Writes one CSV row per checkpoint: bpp, psnr, msssim_db, time_s (encode+decode seconds/image).

Examples
  python scripts/evaluate.py --data kodak --checkpoints checkpoints/tcm_n64_lambda*.pth.tar --N 64 --out results/tcm_n64_kodak.csv
  python scripts/evaluate.py --data kodak --finetuned runs/linear_transforms/checkpoint_best.pth.tar --out results/linear_transforms.csv
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linattn.metrics import crop_padding, msssim_db, pad_to_multiple, psnr  # noqa: E402
from linattn.model import load_finetuned, load_tcm  # noqa: E402

IMAGE_EXT = (".png", ".jpg", ".jpeg")


@torch.no_grad()
def evaluate(net, image_paths, device, recon_dir=None, recon_names=()):
    """Real-bitstream evaluation. Returns (averages, per_image_rows)."""
    net.update()  # build entropy-coder tables
    per_image = []
    for path in image_paths:
        x = transforms.ToTensor()(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        x_pad, padding = pad_to_multiple(x, 128)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = net.compress(x_pad)
        dec = net.decompress(enc["strings"], enc["shape"])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        x_hat = crop_padding(dec["x_hat"], padding).clamp(0, 1)
        n_pixels = x.size(2) * x.size(3)
        name = Path(path).stem
        per_image.append({"image": name,
                          "bpp": sum(len(s[0]) for s in enc["strings"]) * 8.0 / n_pixels,
                          "psnr": psnr(x, x_hat), "msssim_db": msssim_db(x, x_hat), "time_s": elapsed})
        if recon_dir and name in recon_names:
            Path(recon_dir).mkdir(parents=True, exist_ok=True)
            arr = (x_hat.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
            Image.fromarray(arr).save(Path(recon_dir) / f"{name}.png")
    keys = ("bpp", "psnr", "msssim_db", "time_s")
    return {k: sum(r[k] for r in per_image) / len(per_image) for k in keys}, per_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder of test images")
    ap.add_argument("--checkpoints", nargs="*", default=[], help="released TCM checkpoints")
    ap.add_argument("--finetuned", nargs="*", default=[], help="checkpoints from scripts/finetune.py")
    ap.add_argument("--N", type=int, default=64, help="64/96/128 = Small/Middle/Large")
    ap.add_argument("--scope", default="none", choices=["none", "entropy", "transforms", "all"],
                    help="swap attention in released checkpoints (no fine-tuning)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--out", default="results/eval.csv")
    ap.add_argument("--per-image", default=None, help="also write per-image rows to this CSV (checkpoint column included)")
    ap.add_argument("--save-recon", default=None, help="folder to save decoded PNGs of --recon-images")
    ap.add_argument("--recon-images", nargs="*", default=[], help="image stems, e.g. kodim23")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    images = sorted(os.path.join(args.data, f) for f in os.listdir(args.data) if f.lower().endswith(IMAGE_EXT))
    if not images:
        sys.exit(f"no images found in {args.data}")

    rows, per_rows = [], []
    jobs = [(c, False) for c in args.checkpoints] + [(c, True) for c in args.finetuned]
    for ckpt, is_finetuned in jobs:
        net = load_finetuned(ckpt, args.device)[0] if is_finetuned else \
            load_tcm(ckpt, N=args.N, scope=args.scope, device=args.device)
        res, per = evaluate(net, images, args.device, args.save_recon, set(args.recon_images))
        rows.append({"checkpoint": os.path.basename(ckpt), **res})
        per_rows += [{"checkpoint": os.path.basename(ckpt), **r} for r in per]
        print(f"{rows[-1]['checkpoint']}: bpp={res['bpp']:.3f} psnr={res['psnr']:.2f} "
              f"msssim_db={res['msssim_db']:.2f} time_s={res['time_s']:.2f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["checkpoint", "bpp", "psnr", "msssim_db", "time_s"])
        w.writeheader()
        w.writerows(rows)
    if args.per_image:
        Path(args.per_image).parent.mkdir(parents=True, exist_ok=True)
        with open(args.per_image, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["checkpoint", "image", "bpp", "psnr", "msssim_db", "time_s"])
            w.writeheader()
            w.writerows(per_rows)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
