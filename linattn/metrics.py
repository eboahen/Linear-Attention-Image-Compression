"""Image-quality metrics, padding helpers and BD-rate."""
import math

import numpy as np


def psnr(a, b) -> float:
    """PSNR in dB for tensors in [0, 1]."""
    import torch
    mse = torch.mean((a - b) ** 2).item()
    return -10.0 * math.log10(mse)


def msssim_db(a, b) -> float:
    """MS-SSIM in dB: -10 log10(1 - MS-SSIM), tensors in [0, 1]."""
    from pytorch_msssim import ms_ssim
    return -10.0 * math.log10(1.0 - ms_ssim(a, b, data_range=1.0).item())


def pad_to_multiple(x, p: int = 128):
    """Zero-pad a [1,c,h,w] tensor so h and w are multiples of p; return (padded, padding)."""
    import torch.nn.functional as F
    h, w = x.size(2), x.size(3)
    new_h, new_w = (h + p - 1) // p * p, (w + p - 1) // p * p
    left = (new_w - w) // 2
    right = new_w - w - left
    top = (new_h - h) // 2
    bottom = new_h - h - top
    return F.pad(x, (left, right, top, bottom), mode="constant", value=0), (left, right, top, bottom)


def crop_padding(x, padding):
    import torch.nn.functional as F
    left, right, top, bottom = padding
    return F.pad(x, (-left, -right, -top, -bottom))


def bd_rate(rate_ref, psnr_ref, rate_test, psnr_test) -> float:
    """Bjontegaard delta-rate (%) of `test` relative to `ref`; negative = bit savings.

    Cubic fit of log-bitrate as a function of PSNR, integrated over the overlapping PSNR range.
    """
    ref = sorted(zip(psnr_ref, rate_ref))
    test = sorted(zip(psnr_test, rate_test))
    p1, r1 = (np.array(v, dtype=float) for v in zip(*ref))
    p2, r2 = (np.array(v, dtype=float) for v in zip(*test))
    fit1 = np.polyfit(p1, np.log(r1), 3)
    fit2 = np.polyfit(p2, np.log(r2), 3)
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if hi <= lo:
        raise ValueError("PSNR ranges do not overlap")
    int1, int2 = np.polyint(fit1), np.polyint(fit2)
    avg1 = (np.polyval(int1, hi) - np.polyval(int1, lo)) / (hi - lo)
    avg2 = (np.polyval(int2, hi) - np.polyval(int2, lo)) / (hi - lo)
    return float((np.exp(avg2 - avg1) - 1.0) * 100.0)
