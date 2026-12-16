# Spectroformer + Phase-Aware Frequency Query (PAFQ)

DLCV Project (Jul–Nov 2026) · Team **Group04** · Kshitij (230107041), Aditya Kumar Sharma (230107009), Ashutosh Yadav (230107108), Anurag Dawn (230104012)

## 1. Project overview

**Paper:** Khan et al., *Spectroformer: Multi-Domain Query Cascaded Transformer Network for Underwater Image Enhancement*, WACV 2024. [paper](https://openaccess.thecvf.com/content/WACV2024/papers/Khan_Spectroformer_Multi-Domain_Query_Cascaded_Transformer_Network_for_Underwater_Image_Enhancement_WACV_2024_paper.pdf) · [official code](https://github.com/Mdraqibkhan/Spectroformer)

**Findings in the released code.** `checkpoints/best.pth` is a pickled `model_without_CA.mymodel`. In its `MDTA` block, the frequency-domain query:

1. uses only `fft(x).real`, which is the FFT of the even-symmetric part of `x`. All phase information is lost.
2. is never used. `attnf` is computed, but the block returns `project_outf(attn @ vf)`, so the frequency-branch weights get no gradient.

**Our novelty (PAFQ), all in `pafq.py`:**

- `PhaseAwareFDFP`: the full spectrum is rescaled by a learned real, positive factor. Only the log-amplitude changes and the phase is kept exactly. This is motivated by the underwater imaging model, where degradation scales amplitude but preserves phase.
- `MDTA_PAFQ`: the frequency attention is actually used, through a per-head gate: `A = attn + g * (attnf - attn)`.
- Zero initialisation (`g = 0`, last FDFP conv = 0) makes PAFQ identical to the released model at step 0. Both variants are fine-tuned from the same checkpoint with the same budget.
- PAFQ adds no parameters except the per-head gates, and no extra FFTs.

## 2. Environment and dependencies

Tested on Google Colab: Python 3.12, PyTorch 2.x with CUDA, NVIDIA T4 (16 GB).

```bash
git clone https://github.com/Mdraqibkhan/Spectroformer.git && cd Spectroformer
# copy pafq.py from this repository into the Spectroformer folder
pip install -r requirements.txt
```

`requirements.txt`:

```
torch>=2.0
torchvision
pytorch-msssim
pillow
numpy
opencv-python
gdown
```

## 3. Dataset preparation

UIEB comes from the authors' official page: https://li-chongyi.github.io/proj_benchmark (raw-890 and reference-890; the archive passwords are listed there). Redistribution is not allowed, so this repo does not include the data.

The split is fixed: 890 pairs, shuffled with `random.Random(0)`. The first 90 are the test set and the remaining 800 are the training set. Images are resized to 256×256. The exact test filenames are in `test_split.txt`.

```
uw_data/
  train/a  (800 raw)   train/b  (800 reference)
  test/a   (90 raw)    test/b   (90 reference)
```

The notebook `Spectroformer_PAFQ_Colab.ipynb` downloads, extracts, splits and resizes the data automatically.

## 4. Training (fine-tuning from the released checkpoint)

```bash
python pafq.py --variant baseline --ckpt checkpoints/best.pth --train_dir uw_data/train --test_dir uw_data/test --out runs/baseline --steps 2000 --bs 4 --lr 3e-5 --seed 0
python pafq.py --variant pafq     --ckpt checkpoints/best.pth --train_dir uw_data/train --test_dir uw_data/test --out runs/pafq     --steps 2000 --bs 2 --accum 2 --lr 3e-5 --seed 0
```

- PAFQ uses `--bs 2 --accum 2` (same effective batch of 4) because training its now-active frequency branch needs more memory than a 16 GB T4 has at batch 4.
- Adam optimizer with cosine LR schedule. New PAFQ parameters use 10× the base LR.
- Loss is Charbonnier + 0.2·(1 − SSIM).
- Inputs are normalised to [−1, 1], as in the official `dataset.py`.
- Training resumes automatically from `runs/<variant>/last.pth`.

## 5. Inference and evaluation

```bash
# released checkpoint, no fine-tuning
python pafq.py --variant baseline --ckpt checkpoints/best.pth --test_dir uw_data/test --out runs/pretrained --eval_only
# fine-tuned models
python pafq.py --variant baseline --ckpt runs/baseline/final.pth --test_dir uw_data/test --out runs/baseline --eval_only --save_images runs/baseline/images
python pafq.py --variant pafq     --ckpt runs/pafq/final.pth     --test_dir uw_data/test --out runs/pafq     --eval_only --save_images runs/pafq/images
```

The script prints PSNR, SSIM, parameter count (M) and ms/img, and writes them to `runs/<variant>/results_<variant>.txt`.

To check that PAFQ at initialisation equals the released model, run `--eval_only` with both variants on `checkpoints/best.pth`. The PSNR values match (outputs differ only by float32 round-off, about 6e-7).

## 6. Checkpoints and results

| Method | PSNR | SSIM | Params (M) | ms/img (T4) |
|---|---|---|---|---|
| Released checkpoint (no fine-tune) | 27.10 | 0.944 | 2.431 | 114.1 |
| Baseline, fine-tuned (seed 0) | 28.75 | 0.954 | 2.431 | 96.5 |
| **PAFQ (ours), fine-tuned (seed 0)** | **28.81** | **0.954** | 2.431 (+76 gate scalars) | 109.1 |

- UIEB, fixed 800/90 split (`test_split.txt`), 256×256, 2000 fine-tuning steps from the released checkpoint, effective batch 4. PAFQ used batch 2 × accumulation 2 because of T4 memory.
- Learned gates: overall mean |g| = 0.0046. The largest values are in the 128-channel bottleneck (0.0076) and the first full-resolution block (0.0075).
- Timing: the same released network measured 96.5–114.1 ms/img across Colab sessions, so the ms/img difference is within measurement noise.
- Caveat: the released checkpoint scores 27.10 dB on our split, above the paper's 24.96 dB. Its original split is unknown, so our test images probably overlap with its training data. Both variants start from the same weights, so the comparison between them is fair.

**Files**
- `results/` contains `results_*.txt`, `train_log.txt` and the enhanced test images for each run.
- Trained weights are in `checkpoints/`: `pafq_final.pth` (PAFQ) and `baseline_final.pth` (baseline).
  Load with: `python pafq.py --variant pafq --ckpt checkpoints/pafq_final.pth --test_dir uw_data/test --eval_only`

## Report

The one-page report is in `report/Group04_26_DLCV_Project_Report.pdf`. Full results are in `results/RESULTS.md`.

## 7. Code organisation

```
pafq.py                          # our code: PhaseAwareFDFP, MDTA_PAFQ, fine-tune + eval CLI
Spectroformer_PAFQ_Colab.ipynb   # one-click reproduction (data -> sanity checks -> training -> table)
report/                          # one-page LaTeX report
```

All modifications to the original method are the `PhaseAwareFDFP` and `MDTA_PAFQ` classes in `pafq.py`. The rest of the network comes unchanged from the official repo via `--arch model_without_CA`.
