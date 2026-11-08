"""Numpy-only checks. Run: python tests/test_bd_rate.py"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bd_rate import load_curve  # noqa: E402
from linattn.metrics import bd_rate  # noqa: E402

R = Path(__file__).resolve().parents[1] / "results"


def test_identical_curves_give_zero():
    r, p = load_curve(R / "tcm_n64_kodak.csv")
    assert abs(bd_rate(r, p, r, p)) < 1e-9


def test_known_shift():
    r = [0.1, 0.2, 0.4, 0.8]
    p = [28.0, 31.0, 34.0, 37.0]
    assert abs(bd_rate(r, p, [x * 0.9 for x in r], p) - (-10.0)) < 1e-6  # 10% fewer bits


def test_reported_numbers():
    vtm, ours, paper = (load_curve(R / f) for f in ("vtm_results.json", "tcm_n64_kodak.csv", "paper_small_kodak.csv"))
    assert abs(bd_rate(*vtm, *ours) - (-12.08)) < 0.01       # TCM-Small (ours) vs VTM-12.1
    assert abs(bd_rate(*paper, *ours) - 0.15) < 0.01         # ours vs published curve


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
