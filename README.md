# DUNE: Dual Uncertainty-Aware Pseudo-Label DeNoising for Evidential Multi-View Clustering

Official PyTorch implementation of **Dual Uncertainty-Aware Pseudo-Label DeNoising for Evidential Multi-View Clustering (DUNE)**.

## Overview

DUNE addresses intrinsic pseudo-label noise and cross-view semantic conflicts in deep multi-view clustering through a three-phase evidential learning pipeline:

1. **Stage A (Feature-Level Contrastive Pre-training)**: Learns view-invariant $L_2$-normalized representations via cross-view instance-level InfoNCE ($\mathcal{L}_{\text{feat}}$).
2. **Evidence Warmup**: Extracts initial anchored global pseudo-labels via K-Means on Stage A features and calibrates the view-specific Dirichlet evidential heads with the backbone frozen.
3. **Stage B (Joint Evidential Refinement)**: Quantifies both **aleatoric uncertainty** (expected entropy) and **epistemic uncertainty** (Dirichlet vacuity $K/S$) to weight pseudo-label refinement ($\mathcal{L}_{\text{ref}}$), epistemic-weighted distributional contrastive alignment ($\mathcal{L}_{\text{dist}}$), quantile-gated orthogonal prototype clustering ($\mathcal{L}_{\text{clus}} + \mathcal{L}_{\text{ortho}}$), evidential supervision ($\mathcal{L}_{\text{evid}}$), and cluster-balance regularization ($\mathcal{L}_{\text{bal}}$).

## Repository Structure

```text
DUNE/
├── emd_up/                          # Core DUNE package
│   ├── __init__.py
│   ├── datasets.py                  # Multi-view dataset loaders & augmentations
│   ├── models.py                    # ResNet-18 backbone, SharedViewEncoder, EvidenceHead
│   ├── losses.py                    # L_ref, L_dist, L_feat, L_clus, L_evid, L_bal
│   └── utils.py                     # Dual uncertainty weights, Hungarian alignment, metrics
├── common_utils.py                  # Unified multi-view loader & clustering evaluation
├── run_experiment.py                # Core training pipeline (Stage A, Warmup, Stage B)
├── run_infonce_full.py              # Full DUNE on CIFAR-10
├── run_dune_5datasets.py            # Full DUNE on Caltech-2V, Caltech101, CCV, CIFAR-100
├── run_cifar100_full_matched.py     # Matched ResNet-18 DUNE on CIFAR-100 (20 superclasses)
├── run_ytf50_dune.py                # Full DUNE on YTF50 (Stage A + Stage B)
├── run_ytf50_300ep_mid.py           # Final YTF50 Stage B refinement (300-ep Stage A)
├── run_denoising_analysis.py        # Pseudo-label denoising & uncertainty-error diagnostics
├── run_fig4_infonce_30noise.py      # 30% synthetic noise stress test (Figure 4 & Table 4)
├── run_rebuttal_ablations.py        # Component-wise & dual-uncertainty ablations (Table 3/4)
├── run_table3_row8_6datasets.py     # Table 3 Row (8): Full Loss w/o L_evid
├── run_ytf50_ablations.py           # YTF50 matched w/o L_evid and w/o EDL ablations
├── run_figure3_wo_edl_6datasets.py  # Figure 3: w/o EDL (Softmax) baseline across datasets
├── plot_figure3_edl.py              # Reproduces Figure 3 (With vs. Without EDL)
├── run_cifar10_sensitivity.py       # 5x5 (tau_h, tau_p) sensitivity sweep on CIFAR-10
├── run_5datasets_sensitivity.py     # 5x5 (tau_h, tau_p) sensitivity sweep on other 5 datasets
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.11 and PyTorch >= 2.0 on NVIDIA RTX 4090 GPUs.

## Datasets

Place datasets under `./data/`:

| Dataset | Views | Samples | Clusters | Source / Format |
| :--- | :---: | :---: | :---: | :--- |
| **Caltech-2V** | 2 | 1,400 | 7 | `data/Caltech-2V.mat` |
| **CIFAR-10** | 2 | 50,000 | 10 | Auto-downloaded via `torchvision` |
| **Caltech101** | 2 | 8,677 | 101 | `data/2view-caltech101-8677sample.mat` |
| **CIFAR-100** | 2 | 50,000 | 20 | Auto-downloaded via `torchvision` (coarse superclasses) |
| **YTF50** | 2 | 50,000 | 50 | Official YouTube Faces (`aligned_images_DB`, top-50 subjects) |
| **CCV** | 3 | 6,773 | 20 | `data/CCV.mat` |

## Reproducing Paper Results

### 1. Main Benchmark Evaluations (Table 2)
```bash
# CIFAR-10 (Stage A 500 ep + Stage B 50 ep)
python run_infonce_full.py

# Caltech-2V, Caltech101, CCV, and CIFAR-100
python run_dune_5datasets.py
python run_cifar100_full_matched.py

# YTF50 (Stage A 300 ep + Stage B 40 ep)
python run_ytf50_dune.py --stage_a_epochs 300 --stage_b_epochs 40 --output_dir outputs/dune_ytf50_300ep
python run_ytf50_300ep_mid.py
```

### 2. Ablation Studies & EDL Paradigm Comparison (Table 3 & Figure 3)
```bash
# Table 3 component-wise ablations & Row (8) w/o L_evid
python run_rebuttal_ablations.py
python run_table3_row8_6datasets.py

# Figure 3: w/o EDL (Softmax) vs. w/ EDL (Full DUNE)
python run_figure3_wo_edl_6datasets.py
python run_ytf50_ablations.py
python plot_figure3_edl.py
```

### 3. Pseudo-Label Denoising Diagnostics (Table 4 & Figures 4–6)
```bash
python run_denoising_analysis.py
python run_fig4_infonce_30noise.py
```

### 4. Parameter Sensitivity Analysis (Figure 7)
```bash
python run_cifar10_sensitivity.py --load_stage_a outputs/denoising_analysis_v5/stage_a_ckpt.pt --amp
python run_5datasets_sensitivity.py
```

## Main Results (Table 2)

| Metric | Caltech-2V | CIFAR-10 | Caltech101 | CIFAR-100 | YTF50 | CCV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACC (%)** | 66.64 | 82.49 | 56.44 | 44.52 | 84.00 | 31.57 |
| **NMI (%)** | 55.46 | 72.22 | 79.60 | 41.90 | 88.24 | 25.92 |
| **ARI (%)** | 47.00 | 68.19 | 40.12 | 28.02 | 74.63 | 13.43 |
