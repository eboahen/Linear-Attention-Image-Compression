#!/usr/bin/env python
"""Run the full experiment grid, resumably: fine-tune each (scope, seed) then evaluate on Kodak.

Grid: scopes none (Swin control), entropy, transforms  x  seeds 42 123 999, one lambda.
Finished runs (checkpoint + eval CSV present) are skipped, so the script can be re-run after a
Colab disconnect. Outputs go to --workdir (put it on Google Drive).

  python scripts/run_experiments.py --data data/coco --kodak kodak --workdir /content/drive/MyDrive/LIC_TCM_project/runs \\
      --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar --lambda 0.013 --epochs 2
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ["none", "entropy", "transforms"]
NAMES = {"none": "control", "entropy": "linear_entropy", "transforms": "linear_transforms"}


def run(cmd):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def trained(out_dir, epochs):
    """A run counts as trained only if every epoch was logged (so a Colab disconnect mid-run restarts it)."""
    log = out_dir / "log.csv"
    return (out_dir / "checkpoint_best.pth.tar").exists() and log.exists() and \
        sum(1 for _ in open(log)) - 1 >= epochs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--kodak", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lambda", dest="lmbda", type=float, default=0.013)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 123, 999])
    ap.add_argument("--scopes", nargs="*", default=SCOPES, choices=SCOPES)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    work = Path(args.workdir)
    (work / "eval").mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for scope in args.scopes:
            name = f"{NAMES[scope]}_s{seed}"
            out_dir, eval_csv = work / name, work / "eval" / f"{name}.csv"
            if eval_csv.exists():
                print(f"skip {name} (done)")
                continue
            t0 = time.time()
            if not trained(out_dir, args.epochs):
                run([sys.executable, ROOT / "scripts/finetune.py", "--data", args.data, "--checkpoint", args.checkpoint,
                     "--N", args.N, "--lambda", args.lmbda, "--scope", scope, "--epochs", args.epochs, "--lr", args.lr,
                     "--lr-epochs", max(args.epochs - 1, 1), "--batch-size", args.batch_size,
                     "--seed", seed, "--out", out_dir])
            run([sys.executable, ROOT / "scripts/evaluate.py", "--data", args.kodak, "--device", "cuda",
                 "--finetuned", out_dir / "checkpoint_best.pth.tar", "--out", eval_csv,
                 "--per-image", work / "eval" / f"{name}_per_image.csv",
                 "--save-recon", work / "recon" / name, "--recon-images", "kodim23", "kodim15", "kodim01", "kodim13"])
            print(f"done {name} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
