# Data Cleanup from SMILES into Murcko Scaffold for clean training
# Splitting of data into training and validation for the models
# Leave alone, was run once

from collections import defaultdict
import random
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold


#file paths...
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_CSV = DATA_DIR / "BBBP.csv"
TRAIN_CSV = DATA_DIR / "train_scaffold.csv"
VAL_CSV = DATA_DIR / "val_scaffold.csv"

# error log is optional
RDLogger.DisableLog("rdApp.*")

def canonicalize_smiles(smiles: str) -> str | None:
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumHeavyAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True)

# Murcko Scaffold removes terminal side chains
# Purely for grouping
def get_murcko_scaffold(canonical_smiles: str) -> str:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return ""
    core = MurckoScaffold.GetScaffoldForMol(mol)
    return Chem.MolToSmiles(core, canonical=True)


def clean_and_split_bbbp(
    input_csv: str = RAW_CSV,
    train_out: str =TRAIN_CSV,
    val_out: str = VAL_CSV,
    train_frac: float = 0.8, #80/20 split between validation & training data
    seed: int = 42, #random seed (any seed number works)
):
    df = pd.read_csv(input_csv)
    rows = []

    for _, r in df.iterrows():
        smi = canonicalize_smiles(r.get("smiles"))
        label = r.get("p_np")
        if smi is None or pd.isna(label):
            continue
        try:
            y = int(float(label))
        except (ValueError, TypeError):
            continue
        if y not in (0, 1):
            continue
        rows.append({"smiles": smi, "label": y, "scaffold": get_murcko_scaffold(smi)})

    clean_df = pd.DataFrame(rows)

    # Remove conflicting duplicate SMILES if both 0 and 1 appear for the same structure
    conflict_smiles = (
        clean_df.groupby("smiles")["label"].nunique().pipe(lambda s: set(s[s > 1].index))
    )
    if conflict_smiles:
        clean_df = clean_df[~clean_df["smiles"].isin(conflict_smiles)].copy()

    clean_df = clean_df.drop_duplicates(subset=["smiles"], keep="first").reset_index(drop=True)

    # Group by Murcko scaffold so structural analogs stay on one side of the split (for true training)
    groups = defaultdict(list)
    for idx, scaf in enumerate(clean_df["scaffold"]):
        groups[scaf].append(idx)

    rng = random.Random(seed)
    scaffolds = list(groups.items())
    rng.shuffle(scaffolds)
    scaffolds.sort(key=lambda item: len(item[1]), reverse=True)

    target_train = int(round(len(clean_df) * train_frac)) 
    train_idx, val_idx = [], []
    for _, idxs in scaffolds:
        if len(train_idx) + len(idxs) <= target_train: #fill training data first and then when filled, move to val
            train_idx.extend(idxs)
        else:
            val_idx.extend(idxs)

    train_df = clean_df.iloc[sorted(train_idx)].reset_index(drop=True)
    val_df = clean_df.iloc[sorted(val_idx)].reset_index(drop=True)

    assert len(set(train_df["scaffold"]) & set(val_df["scaffold"])) == 0

    train_df.to_csv(train_out, index=False)
    val_df.to_csv(val_out, index=False)
    print(f"Clean rows: {len(clean_df)} | Train: {len(train_df)} | Val: {len(val_df)}")
    return train_df, val_df

clean_and_split_bbbp()