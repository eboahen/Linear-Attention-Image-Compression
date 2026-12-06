# Linear attention in Swin-ChARM (TCM) — CPU latency vs. rate–distortion

CISC 867 (Deep Learning, Queen's University, Fall 2026) project P11. We reproduce TCM
([Liu, Sun, Katto, CVPR 2023](https://github.com/jmliu206/LIC_TCM)), the "Swin-ChARM" baseline, and replace its
shifted-window attention with linear attention ([Katharopoulos et al., 2020](https://arxiv.org/abs/2006.16236)).
The upstream code is **not** copied or modified: `setup_upstream.sh` clones it, and `linattn/` swaps the attention
layers of the loaded model while keeping the pretrained qkv/output weights.

## Results (Kodak, TCM-Small, lambda = 0.013, mean ± std over 3 seeds)

| Variant | bpp | PSNR (dB) | approx. BD-rate* vs control | CPU time, 1 thread (s) |
|---|---|---|---|---|
| Swin control (fine-tuned) | 0.4477 ± 0.0005 | 34.03 ± 0.01 | 0 | 14.53 ± 0.17 |
| Linear-EM (20 entropy-model layers) | 0.4561 ± 0.0023 | 34.02 ± 0.02 | +2.09 ± 0.12 % | 15.71 ± 0.34 (+8.1 %) |
| Linear-ED (18 encoder/decoder/hyperprior layers) | 0.4603 ± 0.0018 | 33.71 ± 0.02 | +9.87 ± 0.13 % | 13.25 ± 1.76 (−8.8 %) |
| Linear-All (38 layers, timed only, not fine-tuned) | – | – | – | 12.33 ± 0.41 (−15.2 %) |

\* Approximate local BD-rate (one lambda only, see `scripts/aggregate.py`), not the full cubic-fit metric.
The hypothesis (>= 20 % lower CPU latency at <= 2 % BD-rate loss) is **not supported**.
Entropy-model attention is only 6.4 % of the CPU forward time, so replacing it cannot give a 20 % saving.
Reproduction: our six-point TCM-Small curve is within +0.15 % BD-rate of the published curve.
Without fine-tuning the replacements damage the model (`results/noft_ablation.csv`: Linear-ED −3.68 dB, +17.4 % bits).

Files in `results/`: `summary.md|json|_tables.tex` (aggregate), `runs_eval/` (per-run and per-image Kodak CSVs, 3 seeds),
`latency_t1.json`, `latency_t2.json` (10-run timings, 1 and 2 threads), `latency.json` (earlier 3-run session),
`check_released.csv`, `tcm_n64_kodak.csv`, `paper_small_kodak.csv`, `vtm_results.json`, `noft_ablation.csv`, `runs_log.txt`.

## Model checkpoints

The fine-tuned checkpoints (3 variants × 3 seeds, about 3 GB in total) are too large for GitHub and are shared on Google Drive:
https://drive.google.com/drive/folders/1sPqI7GMf6wz8knJKW8C2g8iVEdqd5lpN?usp=sharing

Each subfolder is one run (`control_s42`, `linear_entropy_s42`, `linear_transforms_s42`, and the same for seeds 123 and 999).
`checkpoint_best.pth.tar` is the checkpoint with the lowest validation loss and is the one evaluated for the reported results;
`checkpoint_latest.pth.tar` is the last epoch. The released TCM weights are fetched with `scripts/download_checkpoints.py`.
To evaluate a fine-tuned checkpoint (the attention scope is stored inside the file):
`python scripts/evaluate.py --data kodak --finetuned runs/linear_entropy_s42/checkpoint_best.pth.tar --out results/eval.csv`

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

# 4. Fine-tuning grid: Swin control + entropy-only + transforms variants x 3 seeds (resumable), then aggregate
python scripts/prepare_coco.py --src /path/to/coco/val2017 --out data/coco --n 5000 --val 100 --seed 42
python scripts/run_experiments.py --data data/coco --kodak kodak --workdir runs --checkpoint checkpoints/tcm_n64_lambda0.013.pth.tar --lambda 0.013 --epochs 2
python scripts/aggregate.py --workdir runs --kodak kodak            # mean +- std, deltas vs control, per-image analysis
python scripts/make_qualitative.py --kodak kodak --workdir runs --images kodim23 kodim15 kodim01

# 4b. Ablation without fine-tuning (released weights, attention layers replaced)
python scripts/evaluate.py --data kodak --N 64 --checkpoints checkpoints/tcm_n64_lambda0.013.pth.tar --scope entropy --out results/noft_entropy.csv

# 5. Figures
python scripts/make_figures.py --ours results/tcm_n64_kodak.csv --paper results/paper_small_kodak.csv \
       --vtm results/vtm_results.json --latency results/latency.json
```
Only one lambda is trained, so BD-rate for the variants is an *approximate local* BD-rate (see `scripts/aggregate.py`).
`--scope` is one of `none`, `entropy` (20 layers, "Linear-EM" in the report), `transforms` (18 layers, "Linear-ED"), `all` (38).

## Layout

```
linattn/      attention.py (LinearAttention, swap_attention) · model.py (load TCM) · metrics.py (PSNR, MS-SSIM, BD-rate)
scripts/      evaluate · finetune · profile_latency · prepare_coco · vtm_anchor.sh · bd_rate · make_figures · download_checkpoints
tests/        test_bd_rate.py (numpy) · test_attention.py (PyTorch)
results/      Kodak curves, VTM-12.1 anchor, 3-seed per-run/per-image CSVs, summary, latency (10-run), no-fine-tuning ablation
report/       final IEEE-format report (LaTeX source and figures)
```

## Notes
- Seeds 42, 123, 999 (`finetune.py --seed`); the standard deviation is the sample std (n = 3). Released checkpoints are evaluated without retraining, so no seed variance applies.
- Hardware: fine-tuning and bpp/PSNR on a Colab NVIDIA T4; latency on a Colab CPU (Intel Xeon 2.20 GHz, 2 vCPUs, GPU hidden), 512×768 forward pass.
- `time_s` in evaluation CSVs is seconds per image for encode + decode (the upstream script prints "ms" but the value is seconds).
- TCM code: MIT licence, © jmliu206. VTM-12.1: JVET reference software (BSD-3-Clause).
