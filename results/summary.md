Local RD slope (released TCM-Small near lambda=0.013): 0.209 ln(bpp) per dB

| Variant | bpp | PSNR (dB) | MS-SSIM (dB) | dPSNR vs control | dbpp vs control (%) | approx. local BD-rate (%) |
|---|---|---|---|---|---|---|
| Swin control (fine-tuned) | 0.448 ± 0.000 | 34.03 ± 0.01 | 16.95 ± 0.01 | -- | -- | -- |
| Linear, entropy model (20 layers) | 0.456 ± 0.002 | 34.02 ± 0.02 | 16.92 ± 0.03 | -0.01 ± 0.02 | 1.86 ± 0.59 | 2.09 ± 0.12 |
| Linear, transforms + hyperprior (18 layers) | 0.460 ± 0.002 | 33.71 ± 0.02 | 16.62 ± 0.02 | -0.32 ± 0.02 | 2.80 ± 0.51 | 9.87 ± 0.13 |

**linear_entropy**: worst images (dPSNR): kodim23 -0.04, kodim07 -0.04, kodim16 -0.03, kodim15 -0.03, kodim02 -0.02; best: kodim06 +0.01, kodim01 +0.01, kodim13 +0.02; Spearman(texture, dPSNR) = +0.80

**linear_transforms**: worst images (dPSNR): kodim04 -0.59, kodim03 -0.57, kodim15 -0.56, kodim07 -0.50, kodim23 -0.43; best: kodim13 -0.17, kodim21 -0.13, kodim01 -0.09; Spearman(texture, dPSNR) = +0.59
