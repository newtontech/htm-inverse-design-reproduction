# Inverse Design ML Pipeline Reproduction - Design Document

**Date**: 2026-04-06
**Paper**: Wu et al., "Inverse design workflow discovers hole-transport materials tailored for perovskite solar cells", Science 386, 1256-1264 (2024). DOI: 10.1126/science.ads0901

## Goal

Reproduce all machine learning steps from the paper: data curation through molecular featurization, model training, Bayesian optimization, virtual screening, and final analysis/conclusions. Use synthetic data where real experimental data is unavailable.

## Scope

Full ML pipeline reproduction using:
- Real quantum chemical calculations (GFN2-xTB via xtb-python)
- Gaussian Process Regression with Bayesian Optimization (BoTorch/GPyTorch)
- Synthetic PCE training data (noise model calibrated to paper's distribution)
- Demo-scale virtual library (~10K molecules vs paper's ~1M)

## Pipeline Steps

### 1. Data Curation (`01_data_curation.ipynb`)
- Collect SMILES of commercially available aromatic/heteroaromatic building blocks
- Enumerate virtual molecules via Suzuki coupling combinatorial rules
- Build a virtual library of ~10K candidate HTM molecules
- Randomly sample ~150 molecules as initial "experimental" training set
- Generate synthetic PCE values using a physics-informed noise model

### 2. Molecular Featurization (`02_molecular_featurization.ipynb`)
- Compute QM descriptors via GFN2-xTB (xtb-python):
  - HOMO energy, LUMO energy, HOMO-LUMO gap
  - Dipole moment, molecular polarizability
  - Ionization potential, electron affinity
- Compute RDKit molecular descriptors:
  - Molecular weight, TPSA, LogP
  - Number of rings, aromatic rings, rotatable bonds
  - Morgan fingerprints (for similarity)
- Feature selection and correlation analysis

### 3. Model Training (`03_model_training.ipynb`)
- Gaussian Process Regression with Matern kernel (via GPyTorch)
- Train on ~149 molecules with QM descriptors as features, PCE as target
- Cross-validation and hyperparameter optimization
- Feature importance analysis (permutation importance)
- Learning curve analysis

### 4. Bayesian Optimization (`04_bayesian_optimization.ipynb`)
- Implement closed-loop BO with GP surrogate model
- Acquisition function: Expected Improvement (EI) + uncertainty-based exploration
- Simulate multiple BO iterations (select -> "synthesize" -> test -> retrain)
- Track optimization progress over iterations
- Compare random search vs BO-guided search

### 5. Virtual Screening (`05_virtual_screening.ipynb`)
- Apply trained model to full virtual library (~10K molecules)
- Rank candidates by predicted PCE
- Analyze top candidates: structural motifs, chemical features
- Compare AI-selected candidates vs chemist intuition

### 6. Analysis & Conclusions (`06_analysis_conclusions.ipynb`)
- Descriptor-PCE correlation analysis (HOMO, energy gaps as key predictors)
- Chemical space visualization (UMAP/t-SNE)
- Feature importance and model interpretability
- Comparison with paper's findings
- Summary of what the ML workflow revealed

## Technical Stack

| Component | Tool |
|-----------|------|
| Cheminformatics | RDKit |
| QM calculations | xtb-python (GFN2-xTB) |
| ML models | scikit-learn, GPyTorch |
| Bayesian Optimization | BoTorch |
| Data processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Dimensionality reduction | umap-learn |
| Notebook environment | Jupyter |

## Repo Structure

```
inverse-design/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_curation.ipynb
│   ├── 02_molecular_featurization.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_bayesian_optimization.ipynb
│   ├── 05_virtual_screening.ipynb
│   └── 06_analysis_conclusions.ipynb
├── src/
│   ├── __init__.py
│   ├── virtual_library.py
│   ├── featurizer.py
│   ├── gp_model.py
│   ├── bayesian_optimizer.py
│   └── analysis.py
├── data/
│   ├── building_blocks/
│   └── generated/
└── docs/
    └── plans/
```

## Key Differences from Paper

| Aspect | Our reproduction | Paper |
|--------|-----------------|-------|
| Virtual library size | ~10K | ~1M |
| QM calculations | GFN2-xTB only | GFN2-xTB + sTDA + TURBOMOLE |
| Training data | Synthetic PCE | Real experimental HT data |
| BO surrogate | GP with Matern kernel (BoTorch) | GP with metric learning |
| Experimental validation | Not possible | Full HT platform + device fabrication |
| Computational cost | Single workstation | HPC cluster |

## Success Criteria

1. End-to-end pipeline runs from raw SMILES to ranked candidate list
2. BO-guided search outperforms random search in simulation
3. Model identifies HOMO energy and energy gaps as key predictors (consistent with paper)
4. Notebooks are well-documented and reproducible
5. Public GitHub repo is ready for sharing
