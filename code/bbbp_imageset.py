# Turning the CSV data into 224x224 RGB Molecular Image Tensors for the ResNET

from pathlib import Path
import random
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
import torch
from torch.utils.data import Dataset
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

class BBBPDataset(Dataset):
    def __init__(self, csv_path, train=False, seed=42):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.train = train
        self.seed = seed
        self.norm = T.Normalize(MEAN, STD)
        self.cache_dir = Path(CACHE_DIR)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mol = Chem.MolFromSmiles(row["smiles"])
        img = Draw.MolToImage(mol, size=(224, 224)).convert("RGB")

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