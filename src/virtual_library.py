"""
Virtual Library Generation via Suzuki Coupling Enumeration.

Reproduces the virtual library strategy from:
    Wu et al., "Inverse design workflow discovers hole-transport materials
    tailored for perovskite solar cells", Science 386, 1256-1264 (2024).

Enumerates Suzuki cross-coupling products from a set of boronic acid/ester (A)
and aryl halide (B) building blocks, then filters for reasonable HTM candidates.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdPartialCharges
from tqdm import tqdm

# Suzuki coupling SMARTS: aromatic C-B + aromatic C-halide -> aromatic C-C
_SUZUKI_RXN = AllChem.ReactionFromSmarts(
    "[c:1]-[B] . [c:2]-[Br,Cl,I]>>[c:1]-[c:2]"
)


def load_monomers(path: str) -> pd.DataFrame:
    """Load monomer building blocks from a CSV file.

    Expected columns: name, smiles, role
    Role 'A' = boronic acid/ester, 'B' = aryl halide.

    Returns:
        DataFrame with validated SMILES (canonicalized).
    """
    df = pd.read_csv(path)
    canonical = []
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            raise ValueError(f"Invalid SMILES for {row['name']}: {row['smiles']}")
        canonical.append(Chem.MolToSmiles(mol))
    df["smiles"] = canonical
    return df


def enumerate_suzuki_products(
    monomers_a: pd.DataFrame, monomers_b: pd.DataFrame
) -> list[str]:
    """Generate SMILES of Suzuki coupling products for all A+B pairs.

    Uses RDKit's reaction SMARTS to perform the virtual coupling:
    remove boron from the boronic acid/ester, remove halide from the
    aryl halide, and form a new C-C bond.

    Args:
        monomers_a: DataFrame of boronic acid/ester monomers (role 'A').
        monomers_b: DataFrame of aryl halide monomers (role 'B').

    Returns:
        List of canonical SMILES strings for successfully coupled products.
    """
    products = []
    seen = set()

    for _, row_a in tqdm(
        monomers_a.iterrows(), total=len(monomers_a), desc="Suzuki enumeration"
    ):
        mol_a = Chem.MolFromSmiles(row_a["smiles"])
        if mol_a is None:
            continue

        for _, row_b in monomers_b.iterrows():
            mol_b = Chem.MolFromSmiles(row_b["smiles"])
            if mol_b is None:
                continue

            try:
                product_sets = _SUZUKI_RXN.RunReactants((mol_a, mol_b))
            except Exception:
                continue

            for ps in product_sets:
                for product in ps:
                    try:
                        Chem.SanitizeMol(product)
                        smi = Chem.MolToSmiles(product)
                        if smi not in seen:
                            seen.add(smi)
                            products.append(smi)
                    except Exception:
                        continue

    return products


def filter_molecules(
    smiles_list: list[str], min_mw: float = 200, max_mw: float = 1500
) -> list[str]:
    """Filter molecules by molecular weight range for reasonable HTM candidates.

    Args:
        smiles_list: List of SMILES strings.
        min_mw: Minimum molecular weight (Da).
        max_mw: Maximum molecular weight (Da).

    Returns:
        Filtered list of SMILES strings.
    """
    filtered = []
    for smi in tqdm(smiles_list, desc="Filtering by MW"):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mw = Descriptors.ExactMolWt(mol)
        if min_mw <= mw <= max_mw:
            filtered.append(smi)
    return filtered


def build_virtual_library(
    monomer_csv: str, output_path: str, max_products: int = 10000
) -> pd.DataFrame:
    """Full pipeline: load monomers, enumerate products, filter, save.

    Args:
        monomer_csv: Path to monomers CSV file.
        output_path: Path to save the virtual library CSV.
        max_products: Maximum number of products to keep.

    Returns:
        DataFrame with columns: smiles, mw, num_rings, num_aromatic_rings.
    """
    monomers = load_monomers(monomer_csv)
    monomers_a = monomers[monomers["role"] == "A"]
    monomers_b = monomers[monomers["role"] == "B"]

    print(
        f"Loaded {len(monomers_a)} boronic acid/ester (A) and "
        f"{len(monomers_b)} halide (B) monomers"
    )
    print(f"Total possible pairs: {len(monomers_a) * len(monomers_b)}")

    # Enumerate products
    products = enumerate_suzuki_products(monomers_a, monomers_b)
    print(f"Generated {len(products)} unique Suzuki products")

    # Filter by molecular weight
    filtered = filter_molecules(products)
    print(f"After MW filtering: {len(filtered)} molecules")

    # Limit to max_products
    if len(filtered) > max_products:
        np.random.seed(42)
        idx = np.random.choice(len(filtered), max_products, replace=False)
        filtered = [filtered[i] for i in sorted(idx)]
        print(f"Subsampled to {max_products} molecules")

    # Compute properties
    records = []
    for smi in filtered:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        records.append(
            {
                "smiles": smi,
                "mw": Descriptors.ExactMolWt(mol),
                "num_rings": rdMolDescriptors.CalcNumRings(mol),
                "num_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            }
        )

    df = pd.DataFrame(records)

    # Save
    df.to_csv(output_path, index=False)
    print(f"Saved virtual library ({len(df)} molecules) to {output_path}")

    return df


def sample_training_set(
    virtual_lib: pd.DataFrame, n: int = 149, seed: int = 42
) -> pd.DataFrame:
    """Random sample from the virtual library for the training set.

    Args:
        virtual_lib: DataFrame with virtual library (must have 'smiles' column).
        n: Number of molecules to sample.
        seed: Random seed for reproducibility.

    Returns:
        Sampled DataFrame.
    """
    n = min(n, len(virtual_lib))
    return virtual_lib.sample(n=n, random_state=seed).reset_index(drop=True)


def _estimate_homo(smiles: str) -> float:
    """Rough HOMO energy estimate using RDKit Gasteiger charges.

    This is a simplified heuristic: average Gasteiger charge on the
    molecular skeleton correlates loosely with ionization potential / HOMO.

    Returns an approximate HOMO in eV (negative values).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -5.0

    rdPartialCharges.ComputeGasteigerCharges(mol)
    charges = [
        float(atom.GetProp("_GasteigerCharge"))
        for atom in mol.GetAtoms()
        if atom.HasProp("_GasteigerCharge")
    ]
    if not charges:
        return -5.0

    charges = [c for c in charges if np.isfinite(c)]
    if not charges:
        return -5.0

    avg_charge = np.mean(charges)
    homo = -5.0 + avg_charge * 0.3
    return homo


def generate_synthetic_pce(smiles_list: list[str], seed: int = 42) -> np.ndarray:
    """Generate synthetic PCE values using a physics-informed model.

    PCE is correlated with:
    - HOMO energy (peaked around -5.0 eV for good HTMs)
    - Moderate molecular weight (500-800 Da optimal)
    - Aromatic ring count (3-5 optimal)

    Adds Gaussian noise (std ~2%). PCE range: 5-26%, mean ~15%.
    Includes a few outlier high performers (22-26%) and poor performers (5-10%).

    Args:
        smiles_list: List of SMILES strings.
        seed: Random seed.

    Returns:
        numpy array of PCE values (float, in percent).
    """
    rng = np.random.RandomState(seed)

    pce_values = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            pce_values.append(10.0)
            continue

        mw = Descriptors.ExactMolWt(mol)
        num_aromatic = rdMolDescriptors.CalcNumAromaticRings(mol)
        homo = _estimate_homo(smi)

        # HOMO contribution: peaked around -5.0 eV
        homo_score = np.exp(-((homo - (-5.0)) ** 2) / (2 * 0.15**2))

        # MW contribution: peaked around 500-800 Da
        mw_opt = 650.0
        mw_score = np.exp(-((mw - mw_opt) ** 2) / (2 * 200**2))

        # Aromatic ring count contribution: peaked at 3-5
        ar_opt = 4.0
        ar_score = np.exp(-((num_aromatic - ar_opt) ** 2) / (2 * 1.5**2))

        # Combine contributions
        base_pce = 5.0 + 21.0 * homo_score * mw_score * ar_score

        # Add Gaussian noise (std ~2%)
        noise = rng.normal(0, 2.0)
        pce = base_pce + noise

        # Clip to realistic range
        pce = np.clip(pce, 5.0, 26.0)
        pce_values.append(pce)

    pce_array = np.array(pce_values)

    # Add some outlier high performers (~5% of molecules get boosted to 22-26%)
    n_outliers_high = max(1, int(0.05 * len(pce_array)))
    outlier_idx = rng.choice(len(pce_array), n_outliers_high, replace=False)
    pce_array[outlier_idx] = rng.uniform(22.0, 26.0, n_outliers_high)

    # Add some poor performers (~8% get dropped to 5-10%)
    n_outliers_low = max(1, int(0.08 * len(pce_array)))
    remaining = list(set(range(len(pce_array))) - set(outlier_idx))
    if not remaining:
        return pce_array
    if len(remaining) >= n_outliers_low:
        low_idx = rng.choice(remaining, n_outliers_low, replace=False)
    else:
        low_idx = np.array(remaining, dtype=int)
    pce_array[low_idx] = rng.uniform(5.0, 10.0, len(low_idx))

    return pce_array
