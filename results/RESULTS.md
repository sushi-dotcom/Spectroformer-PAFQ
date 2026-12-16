# Results: Spectroformer + Phase-Aware Frequency Query (PAFQ)

## Setup
- **Dataset:** UIEB, fixed 800 train / 90 test split (`random.Random(0)` shuffle of the 890 pairs), resized to 256×256.
- **Start point:** both variants are fine-tuned from the released checkpoint (`checkpoints/best.pth`, saved from `model_without_CA.py`).
- **Budget (identical for both):** 2000 steps, Adam, lr 3e-5 with cosine decay, effective batch 4, Charbonnier + 0.2·(1 − SSIM), seed 0.
- **Hardware:** one NVIDIA Tesla T4 (16 GB), Google Colab.
- PAFQ was trained as batch 2 × 2 gradient-accumulation steps (same effective batch of 4), because at batch 4 it ran out of T4 memory.

## Main results (90 UIEB test images)

| Method | PSNR (dB) ↑ | SSIM ↑ | Params (M) | ms/img (T4) |
|---|---|---|---|---|
| Released checkpoint (no fine-tune) | 27.10 | 0.944 | 2.431 | 114.1 |
| Baseline, fine-tuned | 28.75 | 0.954 | 2.431 | 96.5 |
| **PAFQ (ours), fine-tuned** | **28.81** | **0.954** | 2.431 (+76 gate scalars) | 109.1 |

Exact values from the run logs: baseline PSNR 28.7499 / SSIM 0.954; PAFQ PSNR 28.8050 / SSIM 0.9542.
**PAFQ − baseline: +0.06 dB PSNR, +0.0002 SSIM.**

## Sanity checks
- PAFQ at initialisation (gate = 0, zero-initialised amplitude conv) loads the released weights with exactly the expected key differences: 72 new tensors (24 blocks × FDFP convs + gate), 48 dropped (24 blocks × the unused `q1X1_1` / `q1X1_2`).
- At initialisation PAFQ is mathematically identical to the released network. The math was verified numerically: phase is preserved to 1e-15, and the output stays real.

## Learned gates (how much each block uses the phase-aware frequency query)
Overall mean |g| = **0.0046** (max 0.0112).

| Stage | Mean \|g\| |
|---|---|
| Encoder 1 (16 ch, full res) | 0.0075 |
| Encoder 2 (32 ch) | 0.0014 |
| Encoder 3 (64 ch) | 0.0038 |
| Bottleneck (128 ch) | 0.0076 |
| Decoder 3 (64 ch) | 0.0069 |
| Decoder 2 (32 ch) | 0.0039 |
| Decoder 1 (32 ch, full res) | 0.0047 |
| Refinement (32 ch) | 0.0017 |

Per block: `enc1.0`=0.0104 `enc1.1`=0.0045 `enc2.0`=0.0002 `enc2.1`=0.003 `enc2.2`=0.0009 `enc3.0`=0.0033 `enc3.1`=0.0049 `enc3.2`=0.0032 `enc4.0`=0.0049 `enc4.1`=0.0056 `enc4.2`=0.0088 `enc4.3`=0.0112 `dec3.0`=0.006 `dec3.1`=0.0099 `dec3.2`=0.0047 `dec2.0`=0.0025 `dec2.1`=0.0075 `dec2.2`=0.0016 `dec1.0`=0.0011 `dec1.1`=0.0082 `ref.0`=0.0027 `ref.1`=0.0009 `ref.2`=0.0009 `ref.3`=0.0023

The gates are largest in the bottleneck and the first full-resolution block, where features are most global. This matches the motivation that spectral cues help most with global colour and illumination. All gates are still small after 2000 steps, so a longer training budget could exploit the branch further.

## Training cost
| | Batch | ms/iteration | Time for 2000 steps |
|---|---|---|---|
| Baseline | 4 | ~1,268 | ~42 min |
| PAFQ | 2 × 2 accum | ~1,903 | ~63 min |

PAFQ needs more training memory and time because its frequency branch is now part of the backward pass. In the released code this branch was computed but never used, so it got no gradient.

## Notes and limitations
- **Inference timing noise:** the identical released network measured 95.1 and 114.1 ms/img in two different Colab sessions, so the 96.5 vs 109.1 ms/img difference is within measurement noise.
- **Optimistic absolute numbers:** the released checkpoint scores 27.10 dB on our split, above the paper's reported 24.96 dB. Its original train/test split is unknown, so our test images likely overlap with its training data. Both variants share the same weights, data and schedule, so the baseline-vs-PAFQ comparison is fair.
- **One seed:** this is a single seed with a short budget, so the +0.06 dB gain is indicative, not conclusive.

## Files in this folder
- `pretrained/results_baseline.txt`: released checkpoint evaluation.
- `baseline/` and `pafq/`: `results_*.txt` (metrics), `train_log.txt` (loss every 50 steps), `images/` (enhanced test images).
- Trained weights: `checkpoints/pafq_final.pth` and `checkpoints/baseline_final.pth`.
