"""
Molecular Featurization for Inverse Design of Hole-Transport Materials.

Computes molecular descriptors, fingerprints, and (optionally) xTB quantum
descriptors for a set of SMILES strings, as part of reproducing the ML
workflow from:
    Wu et al., "Inverse design workflow discovers hole-transport materials
    tailored for perovskite solar cells", Science 386, 1256-1264 (2024).
"""

import logging
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors, rdPartialCharges
from sklearn.feature_selection import mutual_info_regression
from tqdm import tqdm

# Use the modern MorganGenerator API (avoids deprecation warning)
_morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

logger = logging.getLogger(__name__)

_xtb_warning_logged = False  # Log the xTB missing warning only once


# ---------------------------------------------------------------------------
# RDKit descriptors
# ---------------------------------------------------------------------------

def compute_rdkit_descriptors(smiles: str) -> dict:
    """Compute molecular descriptors using RDKit.

    Returns a dict with keys:
        MW, LogP, TPSA, num_rings, num_aromatic_rings, num_rotatable_bonds,
        num_H_donors, num_H_acceptors, fraction_sp2, approx_HOMO, approx_LUMO,
        HOMO_LUMO_gap, MolMR, BertzCT, LabuteASA

    Parameters
    ----------
    smiles : str
        SMILES representation of the molecule.

    Returns
    -------
    dict
        Mapping from descriptor name to float value.  Values are ``np.nan``
        for any descriptor that fails to compute.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("Could not parse SMILES: %s", smiles)
        return {}

    desc = {}

    # Basic physical-chemical descriptors
    desc["MW"] = Descriptors.ExactMolWt(mol)
    desc["LogP"] = Descriptors.MolLogP(mol)
    desc["TPSA"] = Descriptors.TPSA(mol)
    desc["num_rings"] = rdMolDescriptors.CalcNumRings(mol)
    desc["num_aromatic_rings"] = rdMolDescriptors.CalcNumAromaticRings(mol)
    desc["num_rotatable_bonds"] = rdMolDescriptors.CalcNumRotatableBonds(mol)
    desc["num_H_donors"] = rdMolDescriptors.CalcNumHBD(mol)
    desc["num_H_acceptors"] = rdMolDescriptors.CalcNumHBA(mol)
    # Compute fraction of sp2 carbons manually
    total_carbons = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    sp2_carbons = sum(
        1
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetHybridization().__str__() == "SP2"
    )
    desc["fraction_sp2"] = sp2_carbons / total_carbons if total_carbons > 0 else 0.0

    # Approximate frontier orbital energies from Gasteiger charges
    # (min charge ~ HOMO proxy, max charge ~ LUMO proxy)
    mol_copy = Chem.RWMol(mol)
    rdPartialCharges.ComputeGasteigerCharges(mol_copy)
    charges = [
        atom.GetDoubleProp("_GasteigerCharge")
        for atom in mol_copy.GetAtoms()
        if not np.isnan(atom.GetDoubleProp("_GasteigerCharge"))
    ]
    if charges:
        min_charge = min(charges)
        max_charge = max(charges)
        desc["approx_HOMO"] = min_charge
        desc["approx_LUMO"] = max_charge
        desc["HOMO_LUMO_gap"] = max_charge - min_charge
    else:
        desc["approx_HOMO"] = np.nan
        desc["approx_LUMO"] = np.nan
        desc["HOMO_LUMO_gap"] = np.nan

    # Topological / shape descriptors
    desc["MolMR"] = Descriptors.MolMR(mol)  # molar refractivity (proxy for refractive ES)
    desc["BertzCT"] = Descriptors.BertzCT(mol)
    desc["LabuteASA"] = Descriptors.LabuteASA(mol)

    return desc


# ---------------------------------------------------------------------------
# Morgan fingerprints
# ---------------------------------------------------------------------------

def compute_morgan_fingerprint(
    smiles: str, radius: int = 2, n_bits: int = 2048
) -> np.ndarray:
    """Compute a Morgan (ECFP-like) fingerprint as a fixed-length bit vector.

    Parameters
    ----------
    smiles : str
        SMILES representation of the molecule.
    radius : int
        Radius of the Morgan fingerprint (default 2).
    n_bits : int
        Length of the bit vector (default 2048).

    Returns
    -------
    np.ndarray
        1-D uint8 array of shape ``(n_bits,)``.  All zeros if the SMILES
        cannot be parsed.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.warning("Could not parse SMILES: %s", smiles)
        return np.zeros(n_bits, dtype=np.uint8)

    if radius != 2 or n_bits != 2048:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    else:
        gen = _morgan_gen
    fp = gen.GetFingerprintAsNumPy(mol)
    return fp.astype(np.uint8)


# ---------------------------------------------------------------------------
# xTB descriptors (optional)
# ---------------------------------------------------------------------------

def compute_xtb_descriptors(smiles: str) -> dict:
    """Attempt to compute quantum descriptors using xTB (GFN2-xTB).

    Tries ``xtb-python`` first, then falls back to ASE with the xTB
    calculator.  Returns an empty dict with a warning if neither is
    available.

    Parameters
    ----------
    smiles : str
        SMILES representation of the molecule.

    Returns
    -------
    dict
        Keys (when available): ``xTB_HOMO``, ``xTB_LUMO``, ``xTB_gap``,
        ``xTB_dipole``, ``xTB_polarizability``.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}

    # --- Attempt 1: xtb-python ---
    try:
        from xtb.libxtb import VERBOSITY_MUTED
        from xtb.interface import Calculator, Param

        mol_h = Chem.AddHs(mol)
        conf = mol_h.GetConformer() if mol_h.GetNumConformers() > 0 else None
        if conf is None:
            # Generate a 3-D conformation
            AllChem.EmbedMolecule(mol_h, randomSeed=42)
            AllChem.MMFFOptimizeMolecule(mol_h)
            conf = mol_h.GetConformer()

        natoms = mol_h.GetNumAtoms()
        numbers = np.array(
            [atom.GetAtomicNum() for atom in mol_h.GetAtoms()], dtype=np.int32
        )
        positions = np.array(
            [list(conf.GetAtomPosition(i)) for i in range(natoms)]
        )

        calc = Calculator(Param.GFN2xTB, numbers, positions)
        calc.set_verbosity(VERBOSITY_MUTED)
        res = calc.singlepoint()

        return {
            "xTB_HOMO": res.get("homo", np.nan),
            "xTB_LUMO": res.get("lumo", np.nan),
            "xTB_gap": res.get("hlgap", np.nan),
            "xTB_dipole": res.get("dipole", np.nan),
            "xTB_polarizability": res.get("polarizability", np.nan),
        }
    except Exception:
        pass

    # --- Attempt 2: ASE + xtb-python calculator ---
    try:
        from ase import Atoms
        from ase.io import rdkit
        from xtb.ase.calculator import XTB

        mol_h = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol_h, randomSeed=42)
        AllChem.MMFFOptimizeMolecule(mol_h)
        atoms = rdkit.mol_to_ase(mol_h)
        atoms.calc = XTB(method="GFN2-xTB")
        energy = atoms.get_potential_energy()

        results = {
            "xTB_HOMO": np.nan,
            "xTB_LUMO": np.nan,
            "xTB_gap": np.nan,
            "xTB_dipole": np.nan,
            "xTB_polarizability": np.nan,
        }
        try:
            homo = atoms.calc.results.get("homo", np.nan)
            lumo = atoms.calc.results.get("lumo", np.nan)
            gap = atoms.calc.results.get("hlgap", np.nan)
            dipole = atoms.calc.results.get("dipole", np.nan)
            polar = atoms.calc.results.get("polarizability", np.nan)
            results.update({
                "xTB_HOMO": homo,
                "xTB_LUMO": lumo,
                "xTB_gap": gap,
                "xTB_dipole": dipole,
                "xTB_polarizability": polar,
            })
        except Exception:
            pass
        return results
    except Exception:
        pass

    global _xtb_warning_logged
    if not _xtb_warning_logged:
        logger.warning(
            "xtb-python is not installed. Skipping xTB quantum descriptors. "
            "Install with: pip install xtb-python"
        )
        _xtb_warning_logged = True
    return {}


# ---------------------------------------------------------------------------
# Combined featurization
# ---------------------------------------------------------------------------

def featurize_molecule(smiles: str) -> dict:
    """Combine all descriptors for a single molecule.

    Parameters
    ----------
    smiles : str
        SMILES representation.

    Returns
    -------
    dict
        All RDKit descriptors, xTB descriptors (if available), plus the
        original SMILES under the key ``smiles``.
    """
    features = {"smiles": smiles}
    features.update(compute_rdkit_descriptors(smiles))
    features.update(compute_xtb_descriptors(smiles))
    return features


# ---------------------------------------------------------------------------
# Batch featurization
# ---------------------------------------------------------------------------

def featurize_dataset(
    df: pd.DataFrame, smiles_col: str = "smiles"
) -> pd.DataFrame:
    """Featurize every molecule in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input data that must contain *smiles_col*.
    smiles_col : str
        Name of the SMILES column (default ``"smiles"``).

    Returns
    -------
    pd.DataFrame
        Original columns plus one column per descriptor / fingerprint bit.
        Fingerprint columns are named ``fp_0``, ``fp_1``, ..., ``fp_2047``.
    """
    records = []
    for smi in tqdm(df[smiles_col], desc="Featurizing molecules"):
        feat = featurize_molecule(smi)
        # Also compute Morgan fingerprint as separate columns
        fp = compute_morgan_fingerprint(smi)
        for i, bit in enumerate(fp):
            feat[f"fp_{i}"] = int(bit)
        records.append(feat)

    feat_df = pd.DataFrame(records)
    # Drop the duplicated smiles column from the features DataFrame
    if "smiles" in feat_df.columns and smiles_col in df.columns:
        feat_df = feat_df.drop(columns=["smiles"])
    # Merge with original DataFrame (preserving original columns)
    result = pd.concat([df.reset_index(drop=True), feat_df], axis=1)
    return result


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

def select_features(
    df: pd.DataFrame,
    target_col: str = "PCE",
    n_features: int = 15,
    corr_threshold: float = 0.95,
) -> list[str]:
    """Select the most informative descriptor columns.

    Procedure:
      1. Identify numeric descriptor columns (excluding SMILES, the target,
         and fingerprint bits).
      2. Drop columns whose absolute Pearson correlation with any other
         column exceeds *corr_threshold* (keeping the one with higher
         correlation to the target).
      3. Rank remaining features by mutual information with *target_col*.
      4. Return the top *n_features*.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain *target_col* and the descriptor columns.
    target_col : str
        Name of the target variable (default ``"PCE"``).
    n_features : int
        Number of features to return (default 15).
    corr_threshold : float
        Absolute correlation above which features are considered redundant
        (default 0.95).

    Returns
    -------
    list[str]
        Names of the selected feature columns.
    """
    # Identify descriptor columns: numeric, not the target, not SMILES, not fp
    exclude = {
        "smiles",
        target_col,
        "pce",  # lowercase alias that may appear
    }
    desc_cols = [
        c
        for c in df.columns
        if c not in exclude
        and not c.startswith("fp_")
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].notna().any()
    ]

    if not desc_cols:
        logger.warning("No descriptor columns found for feature selection.")
        return []

    # Handle case where target column name differs in case
    if target_col not in df.columns:
        # Try lowercase
        target_candidates = [c for c in df.columns if c.lower() == target_col.lower()]
        if target_candidates:
            target_col = target_candidates[0]
        else:
            logger.warning("Target column '%s' not found.", target_col)
            return desc_cols[:n_features]

    target_series = df[target_col].dropna()
    feature_df = df.loc[target_series.index, desc_cols].fillna(0)

    # Step 1: remove highly correlated features
    corr_matrix = feature_df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    # For each correlated pair, drop the one with lower |corr| to target
    to_drop: set[str] = set()
    for col_i in upper.columns:
        for col_j in upper.index:
            if upper.loc[col_j, col_i] > corr_threshold:
                # Keep the feature more correlated with the target
                corr_i = abs(feature_df[col_i].corr(target_series))
                corr_j = abs(feature_df[col_j].corr(target_series))
                if corr_i >= corr_j:
                    to_drop.add(col_j)
                else:
                    to_drop.add(col_i)

    remaining = [c for c in desc_cols if c not in to_drop]
    if not remaining:
        remaining = desc_cols

    # Step 2: mutual information ranking
    X = feature_df[remaining].fillna(0).values
    y = target_series.values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mi = mutual_info_regression(X, y, random_state=42)

    mi_series = pd.Series(mi, index=remaining).sort_values(ascending=False)
    selected = mi_series.head(n_features).index.tolist()
    return selected
