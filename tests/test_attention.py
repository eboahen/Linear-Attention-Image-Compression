"""PyTorch checks (random weights, CPU, a few seconds). Needs the upstream repo: bash setup_upstream.sh
Run: python tests/test_attention.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linattn.attention import LinearAttention, count_attention, swap_attention  # noqa: E402
from linattn.model import build_tcm  # noqa: E402


def test_linear_attention_shapes_and_normalisation():
    att = LinearAttention(dim=32, head_dim=16)
    x = torch.randn(2, 8, 8, 32)
    assert att(x).shape == x.shape
    # attention weights sum to one: with v == constant per head, output equals that constant before projection
    att.embedding_layer.weight.data.zero_(); att.embedding_layer.bias.data.zero_()
    att.embedding_layer.bias.data[64:] = 1.0     # v = 1 everywhere
    att.linear.weight.data = torch.eye(32); att.linear.bias.data.zero_()
    assert torch.allclose(att(x), torch.ones_like(x), atol=1e-4)


def test_swap_counts_and_forward():
    for scope, expected in [("entropy", 20), ("transforms", 18), ("all", 38)]:
        net = build_tcm(N=64).eval()
        assert count_attention(net) == {"swin": 38, "linear": 0}
        assert swap_attention(net, scope) == expected
        assert count_attention(net) == {"swin": 38 - expected, "linear": expected}
        with torch.no_grad():
            out = net(torch.rand(1, 3, 256, 256))
        assert out["x_hat"].shape == (1, 3, 256, 256)


def test_weights_copied():
    net = build_tcm(N=64).eval()
    old = [m for m in net.modules() if type(m).__name__ == "WMSA"][0]
    w = old.embedding_layer.weight.detach().clone()
    swap_attention(net, "all")
    new = [m for m in net.modules() if isinstance(m, LinearAttention)][0]
    assert torch.equal(new.embedding_layer.weight, w)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
