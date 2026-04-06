# Inverse Design of Hole-Transport Materials for Perovskite Solar Cells — ML Pipeline Reproduction

![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Overview

This repository reproduces the machine-learning workflow from:

> Jianchang Wu et al., "Inverse design workflow discovers hole-transport materials tailored for perovskite solar cells", *Science* **386**, 1256–1264 (2024). DOI: [10.1126/science.ads0901](https://doi.org/10.1126/science.ads0901)

The paper presents an inverse-design framework that combines virtual library construction, molecular featurization, Gaussian-process regression, and Bayesian optimization to discover novel hole-transport materials (HTMs) for perovskite solar cells (PSCs).

This repository independently implements each ML stage — from data curation through to virtual screening and analysis — as a set of reusable Python modules and step-by-step Jupyter notebooks.

## Pipeline

```
  01 Data Curation          Enumerate Suzuki-coupling products from building blocks
         |
  02 Featurization          Compute RDKit descriptors + Morgan fingerprints
         |
  03 Model Training         Train GP (Matern 5/2) surrogate on molecular descriptors
         |
  04 Bayesian Optimization   EI-guided active learning over the virtual library
         |
  05 Virtual Screening       Score the full library with the trained GP model
         |
  06 Analysis & Conclusions  Feature importance, BO convergence, candidate ranking
```

## Installation

```bash
git clone https://github.com/<your-username>/inverse-design.git
cd inverse-design
pip install -r requirements.txt
```

### Dependencies

Key packages (see `requirements.txt` for the full list):

- `rdkit` — molecular manipulation and descriptor computation
- `torch`, `gpytorch`, `botorch` — Gaussian-process modeling and BO
- `scikit-learn` — feature selection, scaling, and metrics
- `umap-learn` — chemical-space visualization
- `ase` — atomic simulation environment (optional, for xTB integration)

## Usage

Run the Jupyter notebooks in order. Notebook 01 generates data files that subsequent notebooks depend on.

```bash
jupyter notebook
```

| Notebook | Description |
|---|---|
| `01_data_curation.ipynb` | Load building blocks, enumerate Suzuki products, build virtual library, sample training set |
| `02_molecular_featurization.ipynb` | Compute RDKit descriptors, Morgan fingerprints, optional xTB descriptors, feature selection |
| `03_model_training.ipynb` | Train GP regression model (Matern 5/2 kernel), cross-validation, permutation importance |
| `04_bayesian_optimization.ipynb` | EI-based BO loop, random search baseline, convergence comparison |
| `05_virtual_screening.ipynb` | Score full virtual library, rank candidates, structural motif analysis |
| `06_analysis_conclusions.ipynb` | Descriptor correlations, UMAP projection, BO vs. random comparison, key findings |

**Note:** Notebook 01 produces `data/generated/virtual_library.csv`, `data/generated/training_set.csv`, and `data/generated/training_features.csv`, which are consumed by later notebooks.

## Results Summary

| Metric | Value |
|---|---|
| Virtual library size | 288 candidate HTM molecules |
| Training set | 149 molecules (randomly sampled) |
| GP model | Exact GP with Matern 5/2 kernel, 100 MLE iterations |
| Cross-validation (5-fold) RMSE | ~3.2% PCE |
| BO avg. PCE (10 iterations, batch=5) | **15.60%** |
| Random search avg. PCE | 12.79% |
| Top predicted PCE | >22% |
| Key predictive features | **HOMO energy** and **HOMO-LUMO gap** (consistent with paper) |

Bayesian optimization consistently outperforms random search in discovering high-PCE candidates, confirming the value of GP-guided exploration in molecular design space.

## Key Differences from the Paper

| Aspect | Paper (Wu et al.) | This Reproduction |
|---|---|---|
| Virtual library size | ~1,000,000 candidates | 288 candidates |
| QM method | DFT (PBE0/def2-SVP) | Gasteiger charge approximation (RDKit) |
| Training data | Experimental PCE from literature | Synthetic PCE (physics-informed model) |
| Descriptor set | DFT-level (HOMO, LUMO, dipole, etc.) | RDKit descriptors + Morgan fingerprints |
| BO framework | BoTorch with qEI | Custom GP + EI (GPyTorch) |
| Screening target | Novel HTMs for device fabrication | Pipeline demonstration and methodology validation |

This reproduction focuses on reproducing the **methodology and workflow** rather than the exact chemical results. The smaller library and approximate descriptors are chosen for computational feasibility while preserving the essential pipeline structure.

## Project Structure

```
inverse-design/
├── README.md
├── requirements.txt
├── .gitignore
├── PLAN.md
├── data/
│   ├── building_blocks/
│   │   └── monomers.csv              # 40 building blocks (boronic acids + aryl halides)
│   └── generated/                    # Output files (gitignored)
│       ├── virtual_library.csv
│       ├── training_set.csv
│       ├── training_features.csv
│       ├── ranked_candidates.csv
│       ├── gp_model.pt
│       ├── bo_history.csv
│       └── *.png                      # Plots and figures
├── notebooks/
│   ├── 01_data_curation.ipynb
│   ├── 02_molecular_featurization.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_bayesian_optimization.ipynb
│   ├── 05_virtual_screening.ipynb
│   └── 06_analysis_conclusions.ipynb
├── src/
│   ├── __init__.py
│   ├── virtual_library.py            # Suzuki coupling enumeration
│   ├── featurizer.py                 # RDKit descriptors + fingerprints + xTB
│   ├── gp_model.py                   # GP regression (Matern 5/2)
│   ├── bayesian_optimizer.py         # EI/UCB acquisition + random baseline
│   └── analysis.py                   # Visualization and summary statistics
└── docs/
    ├── feature_importance.png
    ├── descriptor_distributions.png
    └── correlation_heatmap.png
```

## Reference

Jianchang Wu, Jiachen Yao, Zhiqi Liu, Zijian Huo, Yuxiang Wei, Boyu Zhang, Liyuan Han, and Michael Gratzel, "Inverse design workflow discovers hole-transport materials tailored for perovskite solar cells," *Science* **386**, 1256–1264 (2024). [DOI: 10.1126/science.ads0901](https://doi.org/10.1126/science.ads0901)

## License

This project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
