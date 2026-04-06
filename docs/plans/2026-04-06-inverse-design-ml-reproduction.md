# Inverse Design ML Pipeline Reproduction - Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reproduce the complete ML workflow from Wu et al. Science 2024: virtual library generation, QM featurization, GP model training, Bayesian optimization loop, virtual screening, and analysis — using synthetic PCE data where real experimental data is unavailable.

**Architecture:** Six sequential Jupyter notebooks backed by a Python `src/` module. Each notebook corresponds to one step of the paper's ML pipeline. Data flows between notebooks via CSV files in `data/generated/`. The pipeline is designed to run on a single workstation (CPU-only).

**Tech Stack:** Python 3.10, RDKit, PyTorch (CPU), GPyTorch, BoTorch, scikit-learn, pandas, numpy, matplotlib, seaborn, umap-learn, ASE. QM descriptors computed via xtb-python (GFN2-xTB) if installable, else via ASE's built-in calculators as fallback.

**Environment note:** RDKit, PyTorch, scikit-learn, pandas, numpy, matplotlib, seaborn, umap-learn, ASE, and nbformat are already installed. GPyTorch and BoTorch need `pip install`. xtb-python may need `conda install` or building from source — if unavailable, we use ASE-calculated descriptors (Lennard-Jones + empirical HOMO/LUMO) as fallback and clearly document the limitation.

---

### Task 0: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `data/building_blocks/.gitkeep`
- Create: `data/generated/.gitkeep`
- Initialize git repo

**Step 1: Create directory structure**

```bash
mkdir -p src data/building_blocks data/generated notebooks
touch src/__init__.py data/building_blocks/.gitkeep data/generated/.gitkeep
```

**Step 2: Write requirements.txt**

```
rdkit
torch
gpytorch
botorch
scikit-learn
pandas
numpy
matplotlib
seaborn
umap-learn
ase
jupyter
xtb-python
```

**Step 3: Initialize git repo**

```bash
git init
git add .
git commit -m "Initial project scaffold"
```

---

### Task 1: Building Block Collection & Virtual Library Generation

**Files:**
- Create: `src/virtual_library.py`
- Create: `data/building_blocks/monomers.csv`
- Create: `notebooks/01_data_curation.ipynb`

**Step 1: Create monomers.csv**

Collect ~40 representative aromatic/heteroaromatic building blocks used in Suzuki coupling for HTM synthesis. Include boronic acid/ester and halide functionalized monomers. Each row: `name,smiles,role` (role = "A" for boronic acid, "B" for halide).

Include: phenyl, biphenyl, carbazole, triphenylamine, fluorene, thiophene, pyridine, spiro cores, etc. as both A and B types.

**Step 2: Implement src/virtual_library.py**

Key functions:
- `load_monomers(path) -> pd.DataFrame` — load CSV
- `enumerate_suzuki_products(monomers_a, monomers_b) -> list[str]` — generate SMILES of Suzuki products using RDKit's `Chem` module. For each A+B pair, remove the boronic acid/ester and halide, form C-C bond.
- `filter_molecules(smiles_list, min_mw=200, max_mw=1500) -> list[str]` — basic drug-like filters
- `build_virtual_library(monomer_csv, output_path, max_products=10000)` — full pipeline
- `sample_training_set(virtual_lib, n=149, seed=42)` — random sample

**Step 3: Create notebook 01_data_curation.ipynb**

Sections:
1. Introduction — explain the paper's virtual library strategy
2. Load monomers and display statistics
3. Enumerate Suzuki coupling products
4. Filter and build virtual library (target ~10K molecules)
5. Sample training set of 149 molecules
6. Generate synthetic PCE values using a physics-informed model:
   - Base PCE = f(HOMO_energy, gap, MW) + noise
   - PCE range: 5-26%, mean ~16%, std ~4%
   - Add correlation with HOMO energy (peaked around -5.0 eV for optimal HTM)
7. Save `data/generated/virtual_library.csv` and `data/generated/training_set.csv`

**Step 4: Commit**

```bash
git add src/virtual_library.py data/building_blocks/monomers.csv notebooks/01_data_curation.ipynb
git commit -m "feat: virtual library generation and data curation"
```

---

### Task 2: Molecular Featurization

**Files:**
- Create: `src/featurizer.py`
- Create: `notebooks/02_molecular_featurization.ipynb`

**Step 1: Implement src/featurizer.py**

Key functions:
- `compute_rdkit_descriptors(smiles) -> dict` — MW, LogP, TPSA, HOMO (empirical), LUMO (empirical), HOMO-LUMO gap (empirical), num_rings, num_aromatic_rings, num_rotatable_bonds, num_H_donors, num_H_acceptors, fraction_sp2, MolRefES, etc.
- `compute_morgan_fingerprint(smiles, radius=2, n_bits=2048) -> np.array`
- `compute_xtb_descriptors(smiles) -> dict` — try xtb-python for HOMO, LUMO, gap, dipole, polarizability; fall back to ASE/empirical if not available
- `featurize_molecule(smiles) -> dict` — combine all descriptors
- `featurize_dataset(df, smiles_col='smiles') -> pd.DataFrame` — batch featurization with progress bar
- `select_features(df, target_col='PCE', n_features=15) -> list[str]` — correlation-based + RF importance feature selection

For the xTB fallback: Use RDKit's empirical HOMO/LUMO estimates (`Descriptors.MolLogP`, Wildman-Crippen values) and ASE with a simple calculator if xtb-python is unavailable. Document the limitation clearly.

**Step 2: Create notebook 02_molecular_featurization.ipynb**

Sections:
1. Load training set from `data/generated/training_set.csv`
2. Compute RDKit descriptors for all molecules
3. Attempt xTB calculations (with fallback documentation)
4. Compute Morgan fingerprints
5. Feature correlation heatmap
6. Feature selection: remove highly correlated features (r > 0.95), select top 15 by mutual information with PCE
7. Save `data/generated/training_features.csv` and `data/generated/feature_names.txt`

**Step 3: Commit**

```bash
git add src/featurizer.py notebooks/02_molecular_featurization.ipynb
git commit -m "feat: molecular featurization pipeline"
```

---

### Task 3: GP Model Training

**Files:**
- Create: `src/gp_model.py`
- Create: `notebooks/03_model_training.ipynb`

**Step 1: Install dependencies**

```bash
pip install gpytorch botorch
```

**Step 2: Implement src/gp_model.py**

Key classes/functions:
- `ExactGPModel(gpytorch.models.ExactGP)` — GP with Matern 5/2 kernel + constant mean
- `train_gp(X_train, y_train, n_iter=100, lr=0.1) -> model, likelihood` — train GP with type-II MLE
- `predict(model, likelihood, X_test) -> mean, std` — posterior predictions
- `cross_validate(X, y, n_splits=5) -> dict` — k-fold CV with RMSE, MAE, R2
- `permutation_importance(model, X, y, n_repeats=10) -> np.array` — feature importance

**Step 3: Create notebook 03_model_training.ipynb**

Sections:
1. Load featurized training data
2. Standardize features (StandardScaler)
3. Train GP model with train/test split (80/20)
4. Prediction vs actual scatter plot
5. 5-fold cross-validation results
6. Learning curve: train on 20, 40, 60, 80, 100, 120, 149 molecules
7. Permutation feature importance bar chart
8. Residual analysis
9. Save trained model to `data/generated/gp_model.pt`

**Step 4: Commit**

```bash
git add src/gp_model.py notebooks/03_model_training.ipynb
git commit -m "feat: GP model training and evaluation"
```

---

### Task 4: Bayesian Optimization Loop

**Files:**
- Create: `src/bayesian_optimizer.py`
- Create: `notebooks/04_bayesian_optimization.ipynb`

**Step 1: Implement src/bayesian_optimizer.py**

Key functions:
- `class BayesianOptimizer`:
  - `__init__(gp_model, likelihood, candidate_pool, acquisition='EI')` — initialize with trained GP and unlabeled candidates
  - `acquisition_ei(X_candidates) -> np.array` — Expected Improvement
  - `acquisition_ucb(X_candidates, beta=2.0) -> np.array` — Upper Confidence Bound
  - `suggest_candidates(n=5) -> indices` — top-n candidates by acquisition function
  - `update(new_X, new_y)` — add new observations and retrain GP
  - `run_loop(n_iterations=10, batch_size=5, oracle_fn=None) -> history` — full BO loop
- `random_search_baseline(candidate_pool, n_iterations, batch_size, oracle_fn) -> history` — random baseline
- `oracle_function(X, noise_std=0.5) -> y` — simulated experiment using the true PCE model + noise

**Step 2: Create notebook 04_bayesian_optimization.ipynb**

Sections:
1. Load GP model, virtual library, and training data
2. Define oracle function (the synthetic PCE generator from step 1, hidden from BO)
3. Run BO loop for 10 iterations, batch size 5 (50 new "experiments")
4. Run random search baseline for comparison
5. Plot: best PCE found vs number of experiments (BO vs random)
6. Plot: acquisition function values over chemical space
7. Plot: exploration-exploitation balance over iterations
8. Analyze which molecules BO selected vs random
9. Save optimization history to `data/generated/bo_history.csv`

**Step 3: Commit**

```bash
git add src/bayesian_optimizer.py notebooks/04_bayesian_optimization.ipynb
git commit -m "feat: Bayesian optimization loop with comparison to random search"
```

---

### Task 5: Virtual Screening

**Files:**
- Create: `notebooks/05_virtual_screening.ipynb`

**Step 1: Create notebook 05_virtual_screening.ipynb**

Sections:
1. Load trained GP model (after BO updates) and full virtual library
2. Featurize all molecules in virtual library
3. Predict PCE and uncertainty for all candidates
4. Rank by predicted PCE
5. Display top-20 candidates with structures (draw with RDKit)
6. Analyze common structural motifs in top candidates:
   - Amine groups (paper's finding)
   - Aromatic ring count
   - HOMO energy distribution
7. Compare top-20 BO candidates vs top-20 random candidates
8. Predicted PCE distribution for full library
9. Save ranked candidates to `data/generated/ranked_candidates.csv`

**Step 2: Commit**

```bash
git add notebooks/05_virtual_screening.ipynb
git commit -m "feat: virtual screening and candidate ranking"
```

---

### Task 6: Analysis & Conclusions

**Files:**
- Create: `src/analysis.py`
- Create: `notebooks/06_analysis_conclusions.ipynb`

**Step 1: Implement src/analysis.py**

Key functions:
- `plot_descriptor_correlation(df, target='PCE') -> fig` — scatter plots of key descriptors vs PCE
- `plot_chemical_space(df, feature_cols, color_col='PCE') -> fig` — UMAP/t-SNE visualization
- `plot_feature_importance(importance, feature_names) -> fig` — horizontal bar chart
- `plot_bo_convergence(bo_history, random_history) -> fig` — optimization curves
- `summarize_findings(df, top_n=20) -> dict` — extract key statistics

**Step 2: Create notebook 06_analysis_conclusions.ipynb**

Sections:
1. Load all generated data
2. **Descriptor-PCE correlations**: HOMO energy, HOMO-LUMO gap, MW vs PCE (paper found HOMO and gap are decisive)
3. **Chemical space visualization**: UMAP plot colored by PCE, highlighting BO-selected molecules
4. **Feature importance summary**: which descriptors matter most?
5. **BO efficiency**: how many experiments to reach top-10% PCE? BO vs random comparison
6. **Structural insights**: what chemical motifs do top candidates share? (amines, specific heterocycles)
7. **Comparison with paper findings**: table comparing our results vs paper's reported findings
8. **Conclusions**: summary of what the ML workflow demonstrated

**Step 3: Commit**

```bash
git add src/analysis.py notebooks/06_analysis_conclusions.ipynb
git commit -m "feat: analysis, visualization, and conclusions"
```

---

### Task 7: README and Final Polish

**Files:**
- Create: `README.md`
- Create: `.gitignore`

**Step 1: Create .gitignore**

```
__pycache__/
*.pyc
.ipynb_checkpoints/
data/generated/*.csv
data/generated/*.pt
!data/generated/.gitkeep
.DS_Store
```

**Step 2: Write README.md**

Include:
- Project title and reference to the paper
- Overview of the reproduction
- Pipeline diagram (ASCII or mermaid)
- Installation instructions
- Usage: run notebooks in order
- Key results and findings
- Differences from the original paper
- License (MIT)

**Step 3: Final commit and verify**

```bash
git add .gitignore README.md
git commit -m "docs: add README and .gitignore"
# Verify all notebooks are present and src/ is complete
ls notebooks/ src/
```

---

## Execution Notes

- **QM calculations**: xtb-python requires the xtb binary. If `pip install xtb-python` fails (needs conda or compiled binary), the featurizer will use RDKit's empirical descriptors as fallback. The notebook will document this clearly.
- **Synthetic PCE model**: We design the oracle so that HOMO energy around -5.0 eV and moderate HOMO-LUMO gap correlate with high PCE — matching the paper's key finding.
- **Computational cost**: Featurizing 10K molecules with xTB takes ~2-3 hours on CPU. The notebook includes batching and progress bars. For quick testing, a `max_molecules` parameter can limit the library size.
- **GPU**: Not required. All models run on CPU. PyTorch CPU-only is already installed.
