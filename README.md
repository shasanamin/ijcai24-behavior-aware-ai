# Behavior-Aware AI for Human-AI Team Decision Making

Official code release for the IJCAI 2024 paper:

> **Designing Behavior-Aware AI to Improve the Human-AI Team Performance in AI-Assisted Decision Making**  
> Syed Hasan Amin Mahmood, Zhuoran Lu, and Ming Yin  
> *Proceedings of the 33rd International Joint Conference on Artificial Intelligence (IJCAI 2024)*  
> [Paper PDF](https://www.ijcai.org/proceedings/2024/0344.pdf)

## Overview

This repository contains the code and data used to study behavior-aware AI for AI-assisted decision making. The central idea is to train AI models while accounting for how people use AI advice in practice. In the paper, human self-confidence is used as a signal of when accurate AI assistance matters most. This leads to a confidence-based instance weighting strategy that encourages the model to perform better on examples where humans are less reliable on their own.

## Environment Setup

Recommended environment:

- Python 3.9+
- TensorFlow 2.17+
- NumPy, SciPy, pandas, scikit-learn, matplotlib, seaborn, PyYAML

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Data Included in the Repository

The repository includes the data needed for the human-subject analysis and the lightweight parts of the pipeline. Full WoofNette data can be downloaded [here](https://drive.google.com/file/d/1ridMOHmfOp-vkNgwai5EinVcQQJlHDyY/view?usp=share_link).

- `data/pilot_study.csv`: pilot-study annotations used to estimate per-image human confidence and agreement.
- `data/hai_experiment.csv`: main human-AI experiment data used for the reported team-performance analysis.
- `data/pilot_images/`: pilot-study image set.
- `data/hai_images/`: image set used in the main human-AI experiment.
- `data/cm_normalized.npy`: normalized human confusion matrix used for analysis and visualization.

## External Assets Required for the Full WoofNette Pipeline

The confidence-predictor and WoofNette simulation components rely on assets that are too large to distribute in this repository. Configure their locations in `config.yaml`:

```yaml
paths:
  scratch_data: /path/to/woofnette_assets
  scratch_models: /path/to/trained_models
```

Expected contents:

- `paths.scratch_data`
  - `X_train.npy`
  - `X_test.npy`
  - `Y_train.npy`
  - `Y_test.npy`
- `paths.scratch_models`
  - `m_conf_resnet50.keras` after training the confidence predictor
  - `m_agr_resnet50.keras` after training the agreement predictor
  - `m_baseline_resnet50.keras` and `m_complementary_resnet50.keras` if saved from the simulation run

If `paths.scratch_models` is left empty, the code falls back to `paths.scratch_data` for model storage.

## Quick Start

### 1. Run the synthetic experiments

This reproduces the college-admission experiments and writes the required CSVs to `results/college_admission/`.

```bash
python college_admission.py
```

To run a single experiment only:

```bash
python college_admission.py --experiment weighting
python college_admission.py --experiment expertise_overlap
python college_admission.py --experiment confidence_calibration
python college_admission.py --experiment threshold_variation
```

### 2. Train confidence or agreement predictors

This step requires the pilot-study images included in the repository and configured output paths in `config.yaml`.

```bash
python confidence_predictor.py
```

Optional variants:

```bash
python confidence_predictor.py --model confidence
python confidence_predictor.py --model agreement
python confidence_predictor.py --model both --epochs 500
```

The trained models are saved under `paths.scratch_models`.

### 3. Run the WoofNette simulation

This is more computationally demanding part of the codebase. It requires:

- prepared WoofNette arrays in `paths.scratch_data`
- a trained agreement predictor at `paths.scratch_models/m_agr_resnet50.keras`

```bash
python woofnette_simulation.py
```

Simulation outputs are written to `results/woofnette/simulation.csv`.

### 4. Generate figures and summary tables

```bash
python analysis.py
```

`analysis.py` always generates outputs that depend only on the bundled repository data. It also generates result-dependent figures when the corresponding CSVs are available. Missing generated result files are skipped with an explicit message.

Generated artifacts are written to `results/figures/`.


## Reproduction Guide

### Fully reproducible from the repository contents alone

With the files included in this release, you can directly reproduce:

- the main human-subject summary table from `data/hai_experiment.csv`
- figure generation based on bundled human-subject data and image assets
- the synthetic college-admission study after running `college_admission.py`

### Requires additional large assets

The following components require external data or trained models configured through `config.yaml`:

- confidence prediction on WoofNette images
- agreement prediction on WoofNette images
- the large-scale WoofNette simulation


## Citation

```bibtex
@inproceedings{mahmood2024designing,
  title={Designing Behavior-Aware AI to Improve the Human-AI Team Performance in AI-Assisted Decision Making},
  author={Mahmood, Syed Hasan Amin and Lu, Zhuoran and Yin, Ming},
  booktitle={Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence, {IJCAI-24}},
  pages={3106--3114},
  year={2024}
}
```
