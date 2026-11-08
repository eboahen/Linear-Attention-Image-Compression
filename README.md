# Linear attention in Swin-ChARM (TCM) — CPU latency vs. rate–distortion

CISC 867 (Deep Learning, Queen's University, Fall 2026) project P11. We reproduce TCM
([Liu, Sun, Katto, CVPR 2023](https://github.com/jmliu206/LIC_TCM)), the "Swin-ChARM" baseline, and replace its
shifted-window attention with linear attention ([Katharopoulos et al., 2020](https://arxiv.org/abs/2006.16236)).
The upstream code is **not** copied or modified: `setup_upstream.sh` clones it, and `linattn/` swaps the attention
layers of the loaded model while keeping the pretrained qkv/output weights.

## Results so far (Kodak, TCM-Small)

| | Value |
|---|---|
| BD-rate of our reproduction vs. published TCM-Small curve | +0.15 % |
| BD-rate of our reproduction vs. our VTM-12.1 anchor | −12.08 % (paper: −7.39 % against its own anchor) |
| Entropy-model attention share of CPU forward time (1 thread) | 8.3 % |
| Forward latency change, linear attention in entropy model (20 layers) | +0.1 % |
| … in transforms + hyperprior (18 layers), no fine-tuning | −20.7 % |
| … everywhere (38 layers), no fine-tuning | −22.6 % |

Latency numbers are from 3 timed runs (std not recorded) and BD-rate after fine-tuning is still pending;
see `results/`. Training and evaluation commands below produce the rest.

## Setup

```bash
pip install -r requirements.txt
bash setup_upstream.sh                      # clones jmliu206/LIC_TCM into third_party/
python scripts/download_checkpoints.py      # released checkpoints -> checkpoints/
python tests/test_bd_rate.py && python tests/test_attention.py   # quick checks (CPU, seconds)
```
Kodak images go in `kodak/` ([download](https://r0k.us/graphics/kodak/)). On Colab, if you see a numpy
"dtype size changed" error after installing, restart the session instead of reinstalling.

## Usage

```bash
# 1. Reproduce the baseline (real bitstream); one CSV row per checkpoint
python scripts/evaluate.py --data kodak --N 64 --checkpoints checkpoints/tcm_n64_lambda*.pth.tar --out results/tcm_n64_kodak.csv

# 2. VTM-12.1 anchor, then BD-rate
bash scripts/vtm_anchor.sh kodak
python scripts/bd_rate.py --ref results/vtm_results.json --test results/tcm_n64_kodak.csv

# 3. CPU latency: component breakdown and attention variants (entropy / transforms / all)
python scripts/profile_latency.py --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar --threads 1 --runs 10

# 4. Fine-tune a variant and its Swin control (same recipe, same seed), then evaluate
python scripts/prepare_coco.py --src /path/to/coco/train2017 --out data/coco --n 5000 --val 100 --seed 42
python scripts/finetune.py --data data/coco --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar --N 64 --lambda 0.013 \
       --scope transforms --epochs 5 --seed 42 --out runs/linear_transforms_s42     # --scope none = control
python scripts/evaluate.py --data kodak --finetuned runs/linear_transforms_s42/checkpoint_best.pth.tar --out results/linear_transforms_s42.csv

# 5. Figures
python scripts/make_figures.py --ours results/tcm_n64_kodak.csv --paper results/paper_small_kodak.csv \
       --vtm results/vtm_results.json --latency results/latency.json
```
`--scope` is one of `none`, `entropy` (20 layers), `transforms` (18), `all` (38).

## Layout

```
linattn/      attention.py (LinearAttention, swap_attention) · model.py (load TCM) · metrics.py (PSNR, MS-SSIM, BD-rate)
scripts/      evaluate · finetune · profile_latency · prepare_coco · vtm_anchor.sh · bd_rate · make_figures · download_checkpoints
tests/        test_bd_rate.py (numpy) · test_attention.py (PyTorch)
results/      measured Kodak curves, VTM-12.1 anchor, latency measurements
```

## Notes
- Seed: 42 (`finetune.py --seed`). Released checkpoints are evaluated without retraining, so no seed variance applies.
- `time_s` in evaluation CSVs is seconds per image for encode + decode (the upstream script prints "ms" but the value is seconds).
- TCM code: MIT licence, © jmliu206. VTM-12.1: JVET reference software (BSD-3-Clause).
