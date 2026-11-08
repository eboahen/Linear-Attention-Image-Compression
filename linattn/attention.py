"""Global linear attention and a helper that swaps it into a TCM model.

The upstream model (https://github.com/jmliu206/LIC_TCM) is never modified.
We load the pretrained Swin model first, then replace chosen `WMSA` layers
with `LinearAttention`, copying the fused qkv projection and the output
projection so that the pretrained weights are kept (the relative-position
bias tables are dropped, since linear attention has no use for them).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SCOPES = ("none", "entropy", "transforms", "all")


class LinearAttention(nn.Module):
    """Multi-head linear attention (Katharopoulos et al., 2020), feature map elu(x)+1.

    Input and output have shape [b, h, w, c]; attention is global over h*w tokens.
    Parameter names (`embedding_layer`, `linear`) match upstream `WMSA`.
    """

    def __init__(self, dim: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        assert dim % head_dim == 0, "dim must be divisible by head_dim"
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.eps = eps
        self.embedding_layer = nn.Linear(dim, 3 * dim, bias=True)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        qkv = self.embedding_layer(x).reshape(b, h * w, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0
        kv = torch.einsum("bnhd,bnhe->bhde", k, v)               # sum_m phi(k_m) v_m^T
        z = 1.0 / (torch.einsum("bnhd,bhd->bnh", q, k.sum(dim=1)) + self.eps)
        out = torch.einsum("bnhd,bhde,bnh->bnhe", q, kv, z)
        return self.linear(out.reshape(b, h, w, c))


def _is_wmsa(module: nn.Module) -> bool:
    return type(module).__name__ == "WMSA"


def _in_entropy_model(qualified_name: str) -> bool:
    return qualified_name.startswith(("atten_mean", "atten_scale"))


def _selected(qualified_name: str, scope: str) -> bool:
    if scope == "all":
        return True
    entropy = _in_entropy_model(qualified_name)
    return entropy if scope == "entropy" else not entropy  # "transforms"


@torch.no_grad()
def swap_attention(model: nn.Module, scope: str = "entropy") -> int:
    """Replace Swin `WMSA` layers of a TCM model in place; return how many were replaced.

    scope: "entropy"    -> the 20 layers inside the SWAtten modules of the entropy model
           "transforms" -> the 18 layers in the analysis/synthesis transforms and hyperprior
           "all"        -> all 38
           "none"       -> nothing (baseline)
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if scope == "none":
        return 0
    targets = []
    for parent_name, parent in model.named_modules():
        for child_name, child in parent.named_children():
            if _is_wmsa(child):
                full = f"{parent_name}.{child_name}" if parent_name else child_name
                if _selected(full, scope):
                    targets.append((parent, child_name, child))
    for parent, child_name, old in targets:
        new = LinearAttention(old.input_dim, old.head_dim)
        new.embedding_layer.load_state_dict(old.embedding_layer.state_dict())
        new.linear.load_state_dict(old.linear.state_dict())
        param = next(old.parameters())
        new.to(device=param.device, dtype=param.dtype)
        new.train(old.training)
        setattr(parent, child_name, new)
    return len(targets)


def count_attention(model: nn.Module) -> dict:
    """Count remaining Swin and linear attention layers (useful in tests)."""
    swin = sum(_is_wmsa(m) for m in model.modules())
    lin = sum(isinstance(m, LinearAttention) for m in model.modules())
    return {"swin": swin, "linear": lin}
