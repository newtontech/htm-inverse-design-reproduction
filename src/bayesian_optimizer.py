"""
Bayesian Optimization Loop for Inverse Design of Hole-Transport Materials.

Implements BO-guided molecular selection from a virtual library, reproducing
the active-learning strategy from:
    Wu et al., "Inverse design workflow discovers hole-transport materials
    tailored for perovskite solar cells", Science 386, 1256-1264 (2024).
"""

import hashlib
import logging

import gpytorch
import numpy as np
import torch
from scipy.stats import norm

from src.gp_model import ExactGPModel, train_gp, predict
from src.virtual_library import generate_synthetic_pce

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Deterministic Oracle
# ---------------------------------------------------------------------------

def oracle_function(smiles_list):
    """Return deterministic synthetic PCE values for a list of SMILES.

    Uses an MD5 hash of each SMILES to seed the RNG so that repeated calls
    give consistent results, unlike ``generate_synthetic_pce`` which uses a
    global seed.

    Parameters
    ----------
    smiles_list : list[str]
        SMILES strings to evaluate.

    Returns
    -------
    np.ndarray
        PCE values (float, percent) of shape (len(smiles_list),).
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from src.virtual_library import _estimate_homo

    pce_values = []
    for smi in smiles_list:
        # Deterministic seed from SMILES hash
        h = int(hashlib.md5(smi.encode()).hexdigest(), 16) % (2 ** 31)
        rng = np.random.RandomState(h)

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            pce_values.append(10.0)
            continue

        mw = Descriptors.ExactMolWt(mol)
        num_aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)
        homo = _estimate_homo(smi)

        # HOMO contribution: peaked around -5.0 eV
        homo_score = np.exp(-((homo - (-5.0)) ** 2) / (2 * 0.15 ** 2))

        # MW contribution: peaked around 500-800 Da
        mw_opt = 650.0
        mw_score = np.exp(-((mw - mw_opt) ** 2) / (2 * 200 ** 2))

        # Aromatic ring count contribution: peaked at 3-5
        ar_opt = 4.0
        ar_score = np.exp(-((num_aromatic - ar_opt) ** 2) / (2 * 1.5 ** 2))

        base_pce = 5.0 + 21.0 * homo_score * mw_score * ar_score
        noise = rng.normal(0, 2.0)
        pce = np.clip(base_pce + noise, 5.0, 26.0)
        pce_values.append(pce)

    pce_array = np.array(pce_values)

    # Outlier injection (deterministic per list via a seed derived from all SMILES)
    list_hash = int(hashlib.md5("".join(smiles_list).encode()).hexdigest(), 16) % (2 ** 31)
    rng_list = np.random.RandomState(list_hash)

    n_outliers_high = max(1, int(0.05 * len(pce_array)))
    outlier_idx = rng_list.choice(len(pce_array), n_outliers_high, replace=False)
    pce_array[outlier_idx] = rng_list.uniform(22.0, 26.0, n_outliers_high)

    n_outliers_low = max(1, int(0.08 * len(pce_array)))
    remaining = list(set(range(len(pce_array))) - set(outlier_idx))
    if remaining:
        if len(remaining) >= n_outliers_low:
            low_idx = rng_list.choice(remaining, n_outliers_low, replace=False)
        else:
            low_idx = np.array(remaining, dtype=int)
        pce_array[low_idx] = rng_list.uniform(5.0, 10.0, len(low_idx))

    return pce_array


# ---------------------------------------------------------------------------
# BayesianOptimizer
# ---------------------------------------------------------------------------

class BayesianOptimizer:
    """Gaussian-process-based Bayesian optimizer for molecular selection.

    Parameters
    ----------
    model : ExactGPModel
        Trained GP model (will be retrained as new data arrives).
    likelihood : gpytorch.likelihoods.GaussianLikelihood
        Trained likelihood.
    scaler : sklearn.preprocessing.StandardScaler
        Fitted feature scaler.
    X_pool : np.ndarray
        Candidate pool features, already scaled, shape (n_pool, d).
    feature_names : list[str]
        Names of the selected features.
    acquisition : str
        Acquisition function: ``'EI'`` (default) or ``'UCB'``.
    """

    def __init__(self, model, likelihood, scaler, X_pool, feature_names,
                 acquisition="EI"):
        self.model = model
        self.likelihood = likelihood
        self.scaler = scaler
        self.X_pool = X_pool.copy()
        self.feature_names = list(feature_names)
        self.acquisition = acquisition

        # Internal training data (will grow with update calls)
        # Extract current training data from the GP model
        self.X_train = model.train_inputs[0].numpy().copy()
        self.y_train = model.train_targets.numpy().copy()

        # Track which pool indices have been selected
        self.selected_indices = []

    # -------------------------------------------------------------------
    # Acquisition functions
    # -------------------------------------------------------------------

    def acquisition_ei(self, X_candidates):
        """Expected Improvement acquisition function.

        EI = E[max(f(x) - f(x_best), 0)]

        Computed analytically from the GP posterior.

        Parameters
        ----------
        X_candidates : np.ndarray
            Candidate features, shape (n, d).  Should already be scaled.

        Returns
        -------
        np.ndarray
            EI values of shape (n,).
        """
        mean, std = predict(self.model, self.likelihood, X_candidates)

        # Best observed value
        f_best = self.y_train.max()

        # Avoid division by zero
        std_safe = np.where(std > 1e-8, std, 1e-8)

        z = (mean - f_best) / std_safe
        ei = std_safe * (z * norm.cdf(z) + norm.pdf(z))
        ei[std < 1e-8] = 0.0
        return ei

    def acquisition_ucb(self, X_candidates, beta=2.0):
        """Upper Confidence Bound acquisition function.

        UCB = mean + beta * std

        Parameters
        ----------
        X_candidates : np.ndarray
            Candidate features, shape (n, d).  Should already be scaled.
        beta : float
            Exploration-exploitation trade-off parameter (default 2.0).

        Returns
        -------
        np.ndarray
            UCB values of shape (n,).
        """
        mean, std = predict(self.model, self.likelihood, X_candidates)
        return mean + beta * std

    # -------------------------------------------------------------------
    # Candidate suggestion
    # -------------------------------------------------------------------

    def suggest_candidates(self, n=5):
        """Return indices of top-n candidates by acquisition function value.

        Excludes previously selected indices.

        Parameters
        ----------
        n : int
            Number of candidates to suggest (default 5).

        Returns
        -------
        np.ndarray
            Array of pool indices (int) of shape (n,).
        """
        # Mask out already-selected indices
        mask = np.ones(len(self.X_pool), dtype=bool)
        if self.selected_indices:
            mask[self.selected_indices] = False

        candidate_indices = np.where(mask)[0]
        if len(candidate_indices) == 0:
            logger.warning("No remaining candidates in pool.")
            return np.array([], dtype=int)

        X_cand = self.X_pool[candidate_indices]

        if self.acquisition == "EI":
            acq_values = self.acquisition_ei(X_cand)
        elif self.acquisition == "UCB":
            acq_values = self.acquisition_ucb(X_cand)
        else:
            raise ValueError(f"Unknown acquisition function: {self.acquisition}")

        # Top-n
        n_actual = min(n, len(acq_values))
        top_local = np.argsort(acq_values)[::-1][:n_actual]
        return candidate_indices[top_local]

    # -------------------------------------------------------------------
    # Update / retrain
    # -------------------------------------------------------------------

    def update(self, new_X, new_y):
        """Add new observations and retrain the GP from scratch.

        Parameters
        ----------
        new_X : np.ndarray
            New feature matrix, shape (m, d).  Should already be scaled.
        new_y : np.ndarray
            New target values, shape (m,).
        """
        self.X_train = np.vstack([self.X_train, new_X])
        self.y_train = np.concatenate([self.y_train, new_y])

        self.model, self.likelihood = train_gp(
            self.X_train, self.y_train, n_iter=100, lr=0.1
        )
        logger.info(
            "GP retrained with %d total observations. Best PCE: %.2f%%",
            len(self.y_train),
            self.y_train.max(),
        )

    # -------------------------------------------------------------------
    # Full BO loop
    # -------------------------------------------------------------------

    def run_loop(self, oracle_fn, n_iterations=10, batch_size=5):
        """Execute the full Bayesian optimization loop.

        Parameters
        ----------
        oracle_fn : callable
            Function that takes a list of SMILES and returns np.ndarray of PCE.
        n_iterations : int
            Number of BO iterations (default 10).
        batch_size : int
            Number of candidates per iteration (default 5).

        Returns
        -------
        dict
            Keys:
            - ``best_pce_history``: list of best PCE after each iteration.
            - ``all_pce``: list of all PCE values obtained.
            - ``selected_indices``: list of pool indices selected.
            - ``iterations``: list of iteration numbers.
            - ``acq_values_history``: list of acquisition values for selected candidates.
            - ``pred_mean_history``: list of predicted means for selected candidates.
            - ``pred_std_history``: list of predicted stds for selected candidates.
        """
        best_pce_history = []
        all_pce = []
        selected_indices = []
        iterations = []
        acq_values_history = []
        pred_mean_history = []
        pred_std_history = []

        best_so_far = self.y_train.max()

        for it in range(1, n_iterations + 1):
            # 1. Suggest candidates
            indices = self.suggest_candidates(n=batch_size)
            if len(indices) == 0:
                logger.warning("Iteration %d: no candidates available. Stopping.", it)
                break

            # 2. Get SMILES for these pool indices -- we need the caller to
            #    provide a SMILES lookup.  We store the indices and let the
            #    oracle be called externally.
            #    However, the task says oracle_fn takes SMILES. So we need
            #    SMILES.  We'll require the user to set pool_smiles before
            #    calling run_loop, or we pass indices to the oracle.
            #    The cleanest design: the oracle_fn receives pool indices.
            #    But task says "query oracle_fn for their PCE".  We adapt:
            #    if oracle_fn accepts list[int], pass indices; else we need
            #    SMILES.  We'll use a pool_smiles attribute.

            smiles_batch = [self.pool_smiles[i] for i in indices]

            # 3. Query oracle
            pce_batch = oracle_fn(smiles_batch)

            # 4. Record results
            indices_list = indices.tolist()
            selected_indices.extend(indices_list)
            self.selected_indices.extend(indices_list)
            all_pce.extend(pce_batch.tolist())
            best_so_far = max(best_so_far, pce_batch.max())
            best_pce_history.append(best_so_far)
            iterations.append(it)

            # Record GP predictions for selected candidates
            X_sel = self.X_pool[indices]
            pred_mean, pred_std = predict(self.model, self.likelihood, X_sel)
            pred_mean_history.append(pred_mean.tolist())
            pred_std_history.append(pred_std.tolist())

            # Compute acquisition values for the selected candidates
            if self.acquisition == "EI":
                acq_vals = self.acquisition_ei(X_sel)
            else:
                acq_vals = self.acquisition_ucb(X_sel)
            acq_values_history.append(acq_vals.tolist())

            logger.info(
                "Iter %d/%d | Selected %d candidates | "
                "Batch PCE: %.2f - %.2f | Best: %.2f%%",
                it, n_iterations, len(indices),
                pce_batch.min(), pce_batch.max(), best_so_far,
            )

            # 5. Update model
            X_new = self.X_pool[indices]
            self.update(X_new, pce_batch)

        return {
            "best_pce_history": best_pce_history,
            "all_pce": all_pce,
            "selected_indices": selected_indices,
            "iterations": iterations,
            "acq_values_history": acq_values_history,
            "pred_mean_history": pred_mean_history,
            "pred_std_history": pred_std_history,
        }


# ---------------------------------------------------------------------------
# Random Search Baseline
# ---------------------------------------------------------------------------

def random_search_baseline(X_pool, oracle_fn, pool_smiles,
                           n_iterations=10, batch_size=5, seed=42):
    """Random search baseline with the same interface as the BO loop.

    Parameters
    ----------
    X_pool : np.ndarray
        Candidate pool features (unused, kept for API compatibility).
    oracle_fn : callable
        Function that takes a list of SMILES and returns np.ndarray of PCE.
    pool_smiles : list[str]
        SMILES strings corresponding to pool rows.
    n_iterations : int
        Number of iterations (default 10).
    batch_size : int
        Number of candidates per iteration (default 5).
    seed : int
        Random seed (default 42).

    Returns
    -------
    dict
        Same format as ``BayesianOptimizer.run_loop`` return value.
    """
    rng = np.random.RandomState(seed)
    n_pool = len(pool_smiles)

    best_pce_history = []
    all_pce = []
    selected_indices = []
    iterations = []

    # Track which indices have been selected
    available = list(range(n_pool))
    best_so_far = -np.inf

    for it in range(1, n_iterations + 1):
        # Random selection
        n_actual = min(batch_size, len(available))
        if n_actual == 0:
            break

        chosen_pos = rng.choice(len(available), n_actual, replace=False)
        indices = [available.pop(int(p)) for p in sorted(chosen_pos, reverse=True)]
        indices.sort()

        smiles_batch = [pool_smiles[i] for i in indices]
        pce_batch = oracle_fn(smiles_batch)

        selected_indices.extend(indices)
        all_pce.extend(pce_batch.tolist())
        best_so_far = max(best_so_far, pce_batch.max())
        best_pce_history.append(best_so_far)
        iterations.append(it)

        logger.info(
            "Random Iter %d/%d | Batch PCE: %.2f - %.2f | Best: %.2f%%",
            it, n_iterations, pce_batch.min(), pce_batch.max(), best_so_far,
        )

    return {
        "best_pce_history": best_pce_history,
        "all_pce": all_pce,
        "selected_indices": selected_indices,
        "iterations": iterations,
        "acq_values_history": [],
        "pred_mean_history": [],
        "pred_std_history": [],
    }
