# CISE2181 Midterm Project — Track B (PatchCore) · team py_party

**遲睿 (M11417075)** · one-person team · National Yunlin University of Science and Technology

PatchCore anomaly detection on three MVTec AD categories — **carpet** (texture), **transistor** (object) and **screw** (object) — trained on normal images only, plus a study of whether five data augmentations keep an augmented normal image "normal".

## Contents

| Path | What it is |
|---|---|
| `midterm_patchcore.ipynb` | Full pipeline with outputs: data split, augmentations, PatchCore, augmentation study, results and figures |
| `midterm_patchcore.pdf` | PDF print of the notebook |
| `prepare_data.py` | Extracts the three categories from the official MVTec archives and resizes them to 256 px |
| `results/` | All numbers used in the report (CSV / JSON) |
| `figures/` | Figures used in the report |
| `report/` | IEEE-format midterm report (LaTeX source and PDF) |
| `slides/` | 5-minute demo slides |
| `requirements.txt` | Python packages |

## Method in short

- **Backbone:** WideResNet-50-2 (ImageNet), `layer2` + `layer3`, 3×3 local averaging, 1024-d patch features at 28×28.
- **Memory bank:** greedy k-center coreset (128-d random projection), 1% of the patches.
- **Score:** nearest-neighbour distance per patch; image score = max; anomaly map upsampled and Gaussian-smoothed (σ = 4).
- **Input:** images resized to 256 px, center crop 224 px.
- **Validation (no test leakage):** 20% of the normal training images (seed 42) are held out and paired with CutPaste-style synthetic defects. Validation AUROC is used to compare settings; the threshold is the 99th percentile of held-out normal scores. The official test set is only used for the final numbers.
- **Augmentation study:** the memory bank is built from the original images plus one augmented copy of each. A 2% baseline coreset gives the same bank size as the augmented runs (equal-memory control).

## Results (test image AUROC, %)

| Training set | Carpet | Transistor | Screw | Mean |
|---|---:|---:|---:|---:|
| Baseline | 99.0 | 100.0 | 91.7 | 96.9 |
| + H-flip | 98.8 | 99.8 | 93.8 | 97.5 |
| + Rotation | 98.9 | 100.0 | 95.8 | 98.2 |
| + Random crop | 98.9 | 100.0 | 94.8 | 97.9 |
| + Color jitter | 99.0 | 99.7 | 95.0 | 97.9 |
| + Gaussian blur | 98.8 | 99.8 | 92.0 | 96.9 |
| Baseline, 2% coreset (equal memory) | 99.1 | 99.9 | 97.0 | 98.7 |

**Main finding:** the screw gains are a memory-size effect. The augmented runs use a 1% coreset of twice as many patches, so their memory bank is as large as a 2% baseline — and that baseline reaches 97.0% on screw without any augmentation. At equal memory every augmentation lowers screw image AUROC (rotation −1.2, color jitter −2.0, crop −2.3, flip −3.2, blur −5.0 points), and a horizontal flip lowers `thread_side` detection by 11.3 points because mirrored threads enter the memory bank.

See `report/` for pixel AUROC, per-defect-type results and the full discussion.

## How to run

```bash
pip install -r requirements.txt
# 1) download carpet.tar.xz, transistor.tar.xz, screw.tar.xz from
#    https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
python prepare_data.py carpet.tar.xz transistor.tar.xz screw.tar.xz --out data
# 2) download the torchvision ImageNet weights into weights/
#    https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth
# 3) run the notebook (about 40 minutes on a 2-core CPU; set SMOKE=1 for a 1-minute check)
jupyter nbconvert --to notebook --execute --inplace midterm_patchcore.ipynb
```

The dataset and weights are not included in this repository. MVTec AD is licensed CC BY-NC-SA 4.0 by MVTec Software GmbH.

## References

- P. Bergmann et al., "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR 2019.
- K. Roth et al., "Towards Total Recall in Industrial Anomaly Detection," CVPR 2022.
- C.-L. Li et al., "CutPaste: Self-Supervised Learning for Anomaly Detection and Localization," CVPR 2021.
