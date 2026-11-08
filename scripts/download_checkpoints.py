#!/usr/bin/env python
"""Download the released TCM checkpoints (Google Drive links from the upstream README) with gdown.

  pip install gdown && python scripts/download_checkpoints.py            # all seven
  python scripts/download_checkpoints.py --only n64_lambda0.013
"""
import argparse
from pathlib import Path

IDS = {  # name -> Google Drive file id (from https://github.com/jmliu206/LIC_TCM#pretrained-model)
    "n128_lambda0.05": "1TK-CPiD2QwtWJqZoT_OyCtnxdQ7UNP56",
    "n64_lambda0.05": "1Quz6_jGJyaG6LMUbT4JuOhhQWxJN26Kh",
    "n64_lambda0.025": "1rc4E2Rke1Jd8UnLq73NaXbfAdcBGGPKg",
    "n64_lambda0.013": "1UbfQFsrr-Z6SrvZvpX4p1QPta5FCORZ5",
    "n64_lambda0.0067": "17THA1IiPStSO6jG4h5clwkw0ySzgLZID",
    "n64_lambda0.0035": "1x2rfIQAv8RsjM3zEByDdOZJtEcPU5XZT",
    "n64_lambda0.0025": "1zpkW_MCkUWl8nRUlza0L7Fk7dXlXciZd",
}


def main():
    import gdown
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=list(IDS), help="subset to download")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()
    Path(args.out).mkdir(exist_ok=True)
    for name in args.only or IDS:
        dest = Path(args.out) / f"tcm_{name}.pth.tar"
        if not dest.exists():
            gdown.download(id=IDS[name], output=str(dest))


if __name__ == "__main__":
    main()
