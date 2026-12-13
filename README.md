# DIL (CIFAR-LT)

CIFAR-100-LT and CIFAR-10-LT implementation and calibration splits for **Directional Interval Lower-bound Distillation (DIL)**.

## Files

```text
.
├── dil.py                        # DIL loss (directional masking, conditional KD, lower-bound loss)
├── calibration.py                # Relation quality model, teacher calibration, class-pair bias MAP
├── train_cifar.py                # CIFAR-100-LT / CIFAR-10-LT training and evaluation
├── configs/
│   └── main_hyperparams.json     # Hyperparameters used in the paper (CIFAR-LT)
├── calibration/                  # Per-setting splits and offline calibration tables
│   ├── c100_if100/
│   ├── c100_if50/
│   ├── c100_if10/
│   ├── c10_if100/
│   ├── c10_if50/
│   └── c10_if10/
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Hyperparameters

All six CIFAR-LT settings use ResNet-32 (teacher and student), 200 epochs, SGD (momentum 0.9, lr 0.1, weight decay 2e-4, 5 warmup epochs, lr decay x0.1 at epochs 160 and 180), batch size 64, seed 42, and `alpha = 0.99347748571098`, `b_min = 0.3`.

| Setting | $\lambda_{\mathrm{KD}}$ | $\lambda_{\mathrm{low}}$ | $\gamma$ | $t$ | $K$ | $\widehat{\tau}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CIFAR-100-LT (IF100) | 1.0 | 0.20 | 1.5 | 4.0 | 5 | 0.05 |
| CIFAR-100-LT (IF50) | 1.0 | 0.20 | 1.5 | 4.0 | 5 | 0.15 |
| CIFAR-100-LT (IF10) | 1.0 | 0.20 | 1.5 | 4.0 | 5 | 0.00 |
| CIFAR-10-LT (IF100) | 1.0 | 0.30 | 1.5 | 4.0 | 5 | 0.55 |
| CIFAR-10-LT (IF50) | 1.0 | 0.30 | 1.5 | 4.0 | 5 | 0.25 |
| CIFAR-10-LT (IF10) | 1.0 | 0.30 | 1.5 | 4.0 | 5 | 0.50 |

## Calibration Splits

Each folder under `calibration/<setting>/` contains the splits and offline calibration files used in the paper:

- `manifest.json`: long-tailed training indices, class counts, and frequency groups
- `relation_quality.json`: calibration image indices and fitted ranking-quality model
- `classpair_table.pt`: class-pair calibration table
- `pairbias_table.pt`: MAP class-pair bias table

Training and calibration indices are disjoint. At evaluation time, `train_cifar.py` selects $\widehat{\tau} \in [-1, 2]$ on the pixel-deduplicated held-out validation split disjoint from training, calibration, and test sets.

## Usage

Place the frozen teacher checkpoint (`teacher/latest.pt`) and cached multi-view teacher logits (`teacher_views.pt`) alongside the files in `calibration/<setting>/` (or point `--artifacts` to a directory containing them):

```bash
python train_cifar.py c100_if100 \
  --data-root /path/to/cifar \
  --artifacts /path/to/c100_if100_artifacts \
  --pair-bias calibration/c100_if100/pairbias_table.pt \
  --method dil \
  --output runs/c100_if100_dil
```

`--method` supports `dil`, `kd`, `mask`, `lower`, `la`, and `ce`.
