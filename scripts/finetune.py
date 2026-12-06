#!/usr/bin/env python
"""Fine-tune a TCM model, optionally with attention swapped for linear attention.

Use --scope none for the Swin control, so that the control and the variants share one recipe.
Loss: L = bpp + lambda * 255^2 * MSE (as upstream). Adam for the network and a separate Adam for
the entropy-bottleneck auxiliary loss.

  python scripts/finetune.py --data data/coco --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar \\
      --N 64 --lambda 0.013 --scope transforms --epochs 5 --seed 42 --out runs/linear_transforms_s42
"""
import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from compressai.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linattn.attention import count_attention  # noqa: E402
from linattn.model import load_tcm  # noqa: E402


class RateDistortionLoss(nn.Module):
    def __init__(self, lmbda):
        super().__init__()
        self.lmbda, self.mse = lmbda, nn.MSELoss()

    def forward(self, out, target):
        n, _, h, w = target.shape
        bpp = sum(torch.log(l).sum() / (-math.log(2) * n * h * w) for l in out["likelihoods"].values())
        mse = self.mse(out["x_hat"], target)
        return {"loss": self.lmbda * 255 ** 2 * mse + bpp, "bpp": bpp, "mse": mse}


def optimizers(net, lr, aux_lr):
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    main = [p for n, p in sorted(params.items()) if not n.endswith(".quantiles")]
    aux = [p for n, p in sorted(params.items()) if n.endswith(".quantiles")]
    return torch.optim.Adam(main, lr=lr), torch.optim.Adam(aux, lr=aux_lr)


def evaluate(net, loader, criterion, device):
    net.eval()
    tot = {"loss": 0.0, "bpp": 0.0, "mse": 0.0}
    count = 0
    with torch.no_grad():
        for x in loader:
            x = x.to(device)
            res = criterion(net(x), x)
            for k in tot:
                tot[k] += res[k].item() * len(x)
            count += len(x)
    return {k: v / count for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with train/ and test/ subfolders")
    ap.add_argument("--checkpoint", required=True, help="released checkpoint to start from")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--lambda", dest="lmbda", type=float, required=True)
    ap.add_argument("--scope", default="none", choices=["none", "entropy", "transforms", "all"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--aux-lr", type=float, default=1e-3)
    ap.add_argument("--lr-epochs", type=int, nargs="*", default=[], help="epochs at which lr x0.1")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--patch-size", type=int, default=256)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train_tf = transforms.Compose([transforms.RandomCrop(args.patch_size), transforms.ToTensor()])
    val_tf = transforms.Compose([transforms.CenterCrop(args.patch_size), transforms.ToTensor()])
    train_loader = DataLoader(ImageFolder(args.data, split="train", transform=train_tf), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=args.device == "cuda")
    val_loader = DataLoader(ImageFolder(args.data, split="test", transform=val_tf), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)

    net = load_tcm(args.checkpoint, N=args.N, scope=args.scope, device=args.device, eval_mode=False)
    print("attention layers:", count_attention(net))
    criterion = RateDistortionLoss(args.lmbda)
    opt, aux_opt = optimizers(net, args.lr, args.aux_lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, args.lr_epochs, gamma=0.1)

    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log); writer.writerow(["epoch", "train_loss", "val_loss", "val_bpp", "val_mse", "epoch_s"])
    best = float("inf")
    for epoch in range(args.epochs):
        net.train()
        t_epoch = time.perf_counter()
        running, steps = 0.0, 0
        for x in train_loader:
            x = x.to(args.device)
            opt.zero_grad(); aux_opt.zero_grad()
            res = criterion(net(x), x)
            res["loss"].backward()
            if args.clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            opt.step()
            net.aux_loss().backward()
            aux_opt.step()
            running += res["loss"].item(); steps += 1
        sched.step()
        val = evaluate(net, val_loader, criterion, args.device)
        writer.writerow([epoch, running / max(steps, 1), val["loss"], val["bpp"], val["mse"], time.perf_counter() - t_epoch]); log.flush()
        print(f"epoch {epoch}: train {running / max(steps, 1):.4f}  val loss {val['loss']:.4f} "
              f"bpp {val['bpp']:.3f} mse {val['mse']:.5f}", flush=True)
        state = {"state_dict": net.state_dict(), "N": args.N, "scope": args.scope,
                 "lambda": args.lmbda, "seed": args.seed, "epoch": epoch}
        torch.save(state, out / "checkpoint_latest.pth.tar")
        if val["loss"] < best:
            best = val["loss"]
            torch.save(state, out / "checkpoint_best.pth.tar")


if __name__ == "__main__":
    main()
