<div align="center">

# DRONE: <u>D</u>iff<u>r</u>active <u>O</u>ptical <u>N</u>eural N<u>e</u>tworks for Ultra–Light-Weight Medical Image Segmentation

### **Under Review at ISBI 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.01070-b31b1b.svg)](http://arxiv.org/abs/2612.01070)

[Soumitri Chattopadhyay](https://soumitri2001.github.io)<sup>1</sup> · [Yujie Wang](https://yujiewang.info/)<sup>2</sup> · [Debabrata Mandal](https://codejaeger.github.io/)<sup>2</sup> · [Başar Demir](https://basardemir.com)<sup>1</sup> · [Marc Niethammer](https://scholar.google.com/citations?hl=en&user=KqtBi6MAAAAJ&view_op=list_works&sortby=pubdate)<sup>1</sup> · [Praneeth Chakravarthula](https://www.cs.unc.edu/~cpk/)<sup>2</sup>

<sup>1</sup>[UCSD Biomedical Image Analysis Group](https://cseweb.ucsd.edu/~mniethammer/) &nbsp;&nbsp;|&nbsp;&nbsp; <sup>2</sup>[UNC Visual Computing and AI Lab](https://www.visualcomputing.ai/)

</div>

<p align="center">
  <img src="assets/DRONE.png" width="80%" alt="DRONE overview">
</p>

DRONE pairs a passive **diffractive optical neural network (ONN)** encoder (simulated via the Angular Spectrum Method) with an ultra-lightweight (~19K-param) digital decoder for medical image segmentation.

---

## Repository Structure

```text
DRONE/
├── src/
│   ├── __init__.py      # Public package exports
│   ├── optics.py        # Angular Spectrum Method (ASM) & DiffractiveLayer (phase + transmittance)
│   ├── models.py        # DSN, DUNet, and the 8 DRONE variant builders
│   ├── losses.py        # Dice + BCE + Focal-Tversky loss (Section 2.2)
│   ├── metrics.py       # DSC, mIoU, and native-resolution evaluation protocol
│   └── dataset.py       # HAM10000 / ISIC2018 / ISIC2017 dataset loader, splits & augmentations
├── scripts/
│   ├── train.py         # End-to-end training & native-resolution test evaluation
│   ├── evaluate.py      # Standalone native-resolution evaluation (with optional TTA)
│   ├── benchmark.py     # Optical vs. electronic parameter counts, GFLOPs & latency
│   └── visualize.py     # Per-layer diffractive optical intensity maps (Fig. 3)
├── assets/
│   ├── DRONE.png        # Hybrid opto-electronic architecture overview
│   └── results_table.png
├── LICENSE              # MIT License
├── requirements.txt
└── README.md
```

---

## Model Variants

All 8 variants share a 6-layer diffractive encoder ($128\times128$) and a 3-block `Conv3x3-GN-ReLU` + `Conv1x1` decoder, differing along three axes: **Sequential (`dsn`) vs. U-Net skips (`dunet`)**, **Intensity vs. Phase-Aware (`pa_`)** readout, and optional **Optical Attention (`_attn`)** via learnable transmittance masks:

| `--variant` | Architecture | Readout | Optical Attention |
| :--- | :--- | :--- | :---: |
| `dsn` / `pa_dsn` | Sequential D2NN | Intensity / Complex | No |
| `dsn_attn` / `pa_dsn_attn` | Sequential D2NN | Intensity / Complex | Yes |
| `dunet` / `pa_dunet` | Diffractive U-Net ($\mathcal{S}=\{1,3\}$) | Intensity / Complex | No |
| `dunet_attn` / `pa_dunet_attn` | Diffractive U-Net ($\mathcal{S}=\{1,3\}$) | Intensity / Complex | Yes |

---

## Setup

```bash
pip install -r requirements.txt
```

### Dataset Layout

Place the skin lesion datasets under `--data-root` (default `./data`):

```text
data/
├── HAM10000/
│   ├── images/   # *.jpg
│   └── masks/    # *_segmentation.png
├── ISIC2018/
│   ├── images/   # *.jpg
│   └── masks/    # *_segmentation.png
└── ISIC2017/
    ├── images/   # *.jpg
    └── masks/    # *_segmentation.png
```

If a split file (`data/splits_<dataset>.json` or `--split-file`) is not provided, a reproducible 70/10/20% train/val/test split (seed 42) is automatically generated.

---

## Usage

### 1. Training

Paper defaults (`100` epochs, `128×128` input, batch size `16`, Adam `lr=1e-3`, cosine annealing, Dice+BCE+Focal-Tversky loss):

```bash
# Baseline Diffractive Sequential Network (DSN)
python scripts/train.py --variant dsn --dataset isic2018 --data-root /path/to/data

# Phase-Aware DSN (PA-DSN)
python scripts/train.py --variant pa_dsn --dataset isic2018 --data-root /path/to/data

# DSN with Optical Attention (DSN+attn)
python scripts/train.py --variant dsn_attn --dataset isic2017 --data-root /path/to/data

# Diffractive U-Net (DUNet) & Phase-Aware DUNet (PA-DUNet)
python scripts/train.py --variant dunet --dataset ham10000 --data-root /path/to/data
python scripts/train.py --variant pa_dunet --dataset ham10000 --data-root /path/to/data
```

Checkpoints (`best.pt`), `config.json`, `train_log.json`, and native-resolution `test_metrics.json` are saved to `checkpoints/<dataset>_<variant>/` (or `--output-dir`).

### 2. Evaluation (Native Resolution)

```bash
python scripts/evaluate.py --checkpoint checkpoints/isic2018_pa_dsn --data-root /path/to/data
# With 4-way flip test-time augmentation:
python scripts/evaluate.py --checkpoint checkpoints/isic2018_pa_dsn --data-root /path/to/data --tta
```

### 3. Parameter, GFLOPs & Latency Benchmark

```bash
python scripts/benchmark.py
```

### 4. Optical Feature Visualization (Fig. 3)

```bash
python scripts/visualize.py --checkpoint checkpoints/isic2018_dsn --dataset isic2018 --data-root /path/to/data --num-samples 4
```
