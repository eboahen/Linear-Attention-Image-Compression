#!/usr/bin/env python
"""CPU latency: (1) per-component breakdown of the baseline, (2) timing of attention variants.

Forward pass only (no entropy coding), one image, repeated runs after warm-up.

  python scripts/profile_latency.py --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar --threads 1 --runs 10
"""
import argparse
import copy
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linattn.attention import swap_attention  # noqa: E402
from linattn.model import load_tcm  # noqa: E402

# component name -> attribute names of upstream TCM
COMPONENTS = {
    "analysis g_a": ["g_a"],
    "synthesis g_s": ["g_s"],
    "hyper-analysis h_a": ["h_a"],
    "hyper-synthesis": ["h_mean_s", "h_scale_s"],
    "entropy attention (SWAtten)": ["atten_mean", "atten_scale"],
    "entropy convs (cc + lrp)": ["cc_mean_transforms", "cc_scale_transforms", "lrp_transforms"],
}


def timed_forward(net, x):
    t0 = time.perf_counter()
    net(x)
    return time.perf_counter() - t0


@torch.no_grad()
def breakdown(net, x, runs):
    """Sum module wall time per component with forward hooks (top-level modules only)."""
    acc, starts, handles = defaultdict(float), {}, []

    def make_hooks(label):
        def pre(m, inp):
            starts[id(m)] = time.perf_counter()
        def post(m, inp, out):
            acc[label] += time.perf_counter() - starts.pop(id(m))
        return pre, post

    for label, attrs in COMPONENTS.items():
        pre, post = make_hooks(label)
        for attr in attrs:
            mod = getattr(net, attr)
            targets = list(mod) if isinstance(mod, torch.nn.ModuleList) else [mod]
            for t in targets:
                handles.append(t.register_forward_pre_hook(pre))
                handles.append(t.register_forward_hook(post))
    net(x)  # warm-up
    acc.clear()
    total = sum(timed_forward(net, x) for _ in range(runs)) / runs
    for h in handles:
        h.remove()
    result = {k: v / runs for k, v in acc.items()}
    result["remainder (coding, misc.)"] = max(total - sum(result.values()), 0.0)
    result["total"] = total
    return result


@torch.no_grad()
def variants(net, x, runs):
    out = {}
    for scope in ["none", "entropy", "transforms", "all"]:
        m = copy.deepcopy(net).eval()
        n = swap_attention(m, scope)
        m(x)  # warm-up
        times = [timed_forward(m, x) for _ in range(runs)]
        out[scope] = {"layers_swapped": n, "mean_s": statistics.mean(times),
                      "std_s": statistics.pstdev(times), "runs": runs}
    base = out["none"]["mean_s"]
    for v in out.values():
        v["change_pct"] = 100.0 * (v["mean_s"] - base) / base
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="released checkpoint (random weights if omitted)")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="results/latency.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    net = load_tcm(args.checkpoint, N=args.N)
    x = torch.rand(1, 3, args.height, args.width)
    report = {"threads": args.threads, "image": [args.height, args.width],
              "breakdown_s": breakdown(copy.deepcopy(net), x, args.runs),
              "variants": variants(net, x, args.runs)}
    for k, v in report["breakdown_s"].items():
        print(f"{k:32s} {v:7.2f} s  {100 * v / report['breakdown_s']['total']:5.1f}%")
    for k, v in report["variants"].items():
        print(f"swap {k:11s} {v['layers_swapped']:2d} layers  {v['mean_s']:6.2f} +- {v['std_s']:.2f} s  ({v['change_pct']:+.1f}%)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
