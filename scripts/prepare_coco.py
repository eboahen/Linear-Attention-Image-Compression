#!/usr/bin/env python
"""Sample a COCO subset and split it into train/ and test/ folders for fine-tuning.

Images whose shorter side is below --min-side are skipped (random 256x256 crops need them).
The resulting layout is what CompressAI's ImageFolder expects:  OUT/train/*.jpg, OUT/test/*.jpg

  python scripts/prepare_coco.py --src /path/to/coco/train2017 --out data/coco --n 5000 --val 100 --seed 42
"""
import argparse
import random
import shutil
from pathlib import Path

from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with COCO images")
    ap.add_argument("--out", default="data/coco")
    ap.add_argument("--n", type=int, default=5000, help="images to sample")
    ap.add_argument("--val", type=int, default=100, help="images held out for validation")
    ap.add_argument("--min-side", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = sorted(Path(args.src).glob("*.jpg"))
    random.Random(args.seed).shuffle(files)
    kept = []
    for f in files:
        if len(kept) == args.n:
            break
        with Image.open(f) as im:
            if min(im.size) >= args.min_side:
                kept.append(f)
    val, train = kept[:args.val], kept[args.val:]
    for name, group in (("train", train), ("test", val)):
        dst = Path(args.out) / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in group:
            shutil.copy2(f, dst / f.name)
    print(f"{len(train)} train / {len(val)} validation images in {args.out}")


if __name__ == "__main__":
    main()
