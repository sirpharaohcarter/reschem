# Turning the CSV data into 224x224 RGB Molecular Image Tensors for the ResNET

from pathlib import Path
import random
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.transforms import functional as TF

BASE_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = BASE_DIR / "code"
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache"

# Do not change!
# Channel-wise mean and standard dev from ImageNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

class BBBPImageDataset(Dataset):
    def __init__(self, csv_path, train=False, size=224, seed=42, cache_dir=None):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.train = train
        self.seed = seed
        self.norm = T.Normalize(MEAN, STD)
        self.size = size
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _load_img(self, idx, smiles):
        path = self.cache_dir / f"mol_{idx}.png"
        if path.exists():
            return self._read_png(path)

        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            raise ValueError(f"Bruh, Invalid smiles at this index: {idx}: {smiles!r}")

        img = Draw.MolToImage(mol, size=(self.size,self.size)).convert("RGB")
        img.save(self.cache_dir / f"mol_{idx}.png")
        return img

    def _read_png(self, path):
        with Image.open(path) as im:
            return im.convert("RGB")


    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self._load_img(idx, row["smiles"]) #use load image for the caching & SMILES validation

        if self.train:
            rng = random.Random(self.seed + idx)
            rot = rng.choice([0, 90, 180, 270]) #Rotations for the images (90 180 and 270 degrees)
            if rot:
                img = TF.rotate(img, rot)
            if rng.random() < 0.5:
                img = TF.hflip(img)
            if rng.random() < 0.5:
                img = TF.vflip(img)

        x = self.norm(TF.to_tensor(img))
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y

def get_loaders(batch_size=16, seed=42, use_cache=True):
    train_ds = BBBPImageDataset(
        DATA_DIR / "train_scaffold.csv",
        train=True,
        seed=seed,
        cache_dir=(CACHE_DIR / "train") if use_cache else None,
    )
    val_ds = BBBPImageDataset(
        DATA_DIR / "val_scaffold.csv",
        train=False,
        seed=seed,
        cache_dir=(CACHE_DIR / "val") if use_cache else None,
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )

if __name__ == "__main__":
    train_loader, val_loader = get_loaders(batch_size = 16, seed=42, use_cache=True)
    xb, yb = next(iter(train_loader))
    print("xb:", xb.shape, "yb:", yb.shape, "val len:", len(val_loader.dataset))