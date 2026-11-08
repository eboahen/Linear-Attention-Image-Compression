"""Build the TCM model from the upstream repo, load weights, optionally swap attention."""
import os
import sys
from pathlib import Path

import torch

from .attention import swap_attention

UPSTREAM_DIR = Path(os.environ.get("TCM_REPO") or Path(__file__).resolve().parents[1] / "third_party" / "LIC_TCM")


def _import_tcm():
    if not UPSTREAM_DIR.exists():
        raise FileNotFoundError(
            f"Upstream TCM code not found at {UPSTREAM_DIR}. Run `bash setup_upstream.sh` "
            "or set TCM_REPO to your clone of https://github.com/jmliu206/LIC_TCM."
        )
    sys.path.insert(0, str(UPSTREAM_DIR))
    from models import TCM  # noqa: E402  (upstream package)
    return TCM


def build_tcm(N: int = 64, M: int = 320, device: str = "cpu"):
    TCM = _import_tcm()
    net = TCM(config=[2, 2, 2, 2, 2, 2], head_dim=[8, 16, 32, 32, 16, 8],
              drop_path_rate=0.0, N=N, M=M)
    return net.to(device)


def load_tcm(checkpoint: str | None = None, N: int = 64, scope: str = "none",
             device: str = "cpu", eval_mode: bool = True):
    """Return a TCM model with released (Swin) weights, optionally with attention swapped.

    The pretrained Swin weights are loaded first with upstream's loader; then the layers
    selected by `scope` ("none", "entropy", "transforms", "all") are replaced by linear
    attention, keeping their qkv/output projections. For checkpoints saved by
    scripts/finetune.py use `load_finetuned` instead.
    """
    net = build_tcm(N=N, device=device)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location=device)
        net.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()})
    swap_attention(net, scope)
    return net.eval() if eval_mode else net


def load_finetuned(checkpoint: str, device: str = "cpu"):
    """Load a checkpoint written by scripts/finetune.py (stores N and scope)."""
    ckpt = torch.load(checkpoint, map_location=device)
    net = build_tcm(N=ckpt["N"], device=device)
    swap_attention(net, ckpt["scope"])  # structure first, then weights
    net.load_state_dict({k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()})
    return net.eval(), ckpt
