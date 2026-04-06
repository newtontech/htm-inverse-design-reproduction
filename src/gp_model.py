"""
Gaussian Process Model for Materials Property Prediction.

Implements GP regression with a Matern 5/2 kernel as a surrogate model,
part of reproducing the ML workflow from:
    Wu et al., "Inverse design workflow discovers hole-transport materials
    tailored for perovskite solar cells", Science 386, 1256-1264 (2024).
"""

import logging
import warnings

import gpytorch
import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GP Model Definition
# ---------------------------------------------------------------------------

class ExactGPModel(gpytorch.models.ExactGP):
    """Exact Gaussian Process with Matern 5/2 kernel and constant mean.

    Parameters
    ----------
    train_x : torch.Tensor
        Training inputs of shape (n, d).
    train_y : torch.Tensor
        Training targets of shape (n,).
    likelihood : gpytorch.likelihoods.GaussianLikelihood
        The likelihood for the GP model.
    """

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5)
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_gp(X_train, y_train, n_iter=100, lr=0.1):
    """Train a GP model via type-II MLE (marginal log likelihood).

    Parameters
    ----------
    X_train : np.ndarray
        Training features of shape (n, d).
    y_train : np.ndarray
        Training targets of shape (n,).
    n_iter : int
        Number of optimizer iterations (default 100).
    lr : float
        Learning rate for Adam (default 0.1).

    Returns
    -------
    model : ExactGPModel
        Trained GP model in eval mode.
    likelihood : gpytorch.likelihoods.GaussianLikelihood
        Trained likelihood in eval mode.
    """
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.float32)

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(X_tensor, y_tensor, likelihood)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for i in range(n_iter):
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = -mll(output, y_tensor)
        loss.backward()
        optimizer.step()

        if (i + 1) % 50 == 0:
            logger.info(
                "Iter %d/%d - Loss: %.3f  noise: %.3f",
                i + 1, n_iter, loss.item(),
                likelihood.noise.item(),
            )

    model.eval()
    likelihood.eval()
    return model, likelihood


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict(model, likelihood, X_test):
    """Compute posterior predictive mean and standard deviation.

    Parameters
    ----------
    model : ExactGPModel
        Trained GP model.
    likelihood : gpytorch.likelihoods.GaussianLikelihood
        Trained likelihood.
    X_test : np.ndarray
        Test inputs of shape (n_test, d).

    Returns
    -------
    mean : np.ndarray
        Predictive mean of shape (n_test,).
    std : np.ndarray
        Predictive standard deviation of shape (n_test,).
    """
    X_tensor = torch.tensor(X_test, dtype=torch.float32)

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(X_tensor))
        mean = preds.mean.numpy()
        std = preds.stddev.numpy()

    return mean, std


# ---------------------------------------------------------------------------
# Cross-Validation
# ---------------------------------------------------------------------------

def cross_validate(X, y, n_splits=5, n_iter=100):
    """K-fold cross-validation for GP model.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n, d).
    y : np.ndarray
        Target array of shape (n,).
    n_splits : int
        Number of folds (default 5).
    n_iter : int
        Training iterations per fold (default 100).

    Returns
    -------
    dict
        Keys: 'rmse', 'mae', 'r2' (mean across folds), and
        'fold_results' (list of per-fold dicts with 'rmse', 'mae', 'r2').
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        model, likelihood = train_gp(X_tr, y_tr, n_iter=n_iter)
        y_pred, _ = predict(model, likelihood, X_te)

        fold_rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        fold_mae = mean_absolute_error(y_te, y_pred)
        fold_r2 = r2_score(y_te, y_pred)

        fold_results.append({
            "rmse": fold_rmse,
            "mae": fold_mae,
            "r2": fold_r2,
        })
        logger.info(
            "Fold %d/%d - RMSE: %.3f  MAE: %.3f  R2: %.3f",
            fold_idx + 1, n_splits, fold_rmse, fold_mae, fold_r2,
        )

    summary = {
        "rmse": np.mean([f["rmse"] for f in fold_results]),
        "mae": np.mean([f["mae"] for f in fold_results]),
        "r2": np.mean([f["r2"] for f in fold_results]),
        "fold_results": fold_results,
    }
    return summary


# ---------------------------------------------------------------------------
# Permutation Feature Importance
# ---------------------------------------------------------------------------

def permutation_importance_gp(model, likelihood, X_test, y_test, n_repeats=10):
    """Compute permutation feature importance for a trained GP.

    For each feature, shuffle its values (n_repeats times) and measure the
    increase in MSE relative to the unpermuted predictions.

    Parameters
    ----------
    model : ExactGPModel
        Trained GP model.
    likelihood : gpytorch.likelihoods.GaussianLikelihood
        Trained likelihood.
    X_test : np.ndarray
        Test inputs of shape (n_test, d).
    y_test : np.ndarray
        True test targets of shape (n_test,).
    n_repeats : int
        Number of shuffling repeats per feature (default 10).

    Returns
    -------
    np.ndarray
        Importance scores of shape (d,). Higher = more important.
    """
    y_pred_base, _ = predict(model, likelihood, X_test)
    base_mse = mean_squared_error(y_test, y_pred_base)

    n_features = X_test.shape[1]
    importances = np.zeros(n_features)

    rng = np.random.RandomState(42)

    for j in range(n_features):
        mse_increases = []
        for _ in range(n_repeats):
            X_permuted = X_test.copy()
            rng.shuffle(X_permuted[:, j])
            y_pred_perm, _ = predict(model, likelihood, X_permuted)
            perm_mse = mean_squared_error(y_test, y_pred_perm)
            mse_increases.append(perm_mse - base_mse)
        importances[j] = np.mean(mse_increases)

    return importances
