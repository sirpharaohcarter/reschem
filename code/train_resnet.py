from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models
import numpy as np

from bbbp_imageset import get_loaders

from sklearn.metrics import roc_auc_score
import argparse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
CKPT_PATH = MODEL_DIR / "best_resnet18_bbbp.pt"

# I don't have dedicated gpu, but if you have one this will run on it!
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Pre-Trained ResNet18
def build_resnet18(dropout_p: float = 0.3) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features

    # Why write a custom forward when torch does it for you
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_p), #prevent overfitting
        nn.Linear(in_features, 1), # linear transformation to scalar output
    )
    return model

def train_one_epoch(model: nn.Module, 
                    loader, 
                    criterion: nn.Module, 
                    optimizer: torch.optim.Optimizer, 
                    device: torch.device
                    ) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device).float()

        optimizer.zero_grad() # clears prev grads
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        batch_size = yb.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)

# Evaluation using Receive Operator Characteristic / Area Under Curve for comparison
# skip gradient tracking, this is purely eval
@torch.no_grad()
def evaluate_roc_auc(model: nn.Module,
                    loader,
                    device: torch.device
                    ) -> float:
    model.eval()
    y_true = []
    y_prob = []

    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
        y_prob.append(probs)
        y_true.append(yb.numpy())

    y_true_arr = np.concatenate(y_true)
    y_prob_arr = np.concatenate(y_prob)
    return float(roc_auc_score(y_true_arr, y_prob_arr))

# argument parser for retrials and beter turning
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on BBBP")
    parser.add_argument("--run-name", type=str, default="resnet18_v2_tuned")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr-backbone", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":

    #Just fillers for the ResNET parameters, all specified through the arg parsing
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = get_device()
    train_loader, val_loader = get_loaders(
        batch_size=args.batch_size, seed=args.seed, use_cache=True
    )
    model = build_resnet18(dropout_p=args.dropout).to(device)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODEL_DIR / f"{args.run_name}.pt"

    backbone_params = [
        p for n, p in model.named_parameters() if not n.startswith("fc.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": model.fc.parameters(), "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    criterion = nn.BCEWithLogitsLoss()

    best_auc = float("-inf")
    epochs_no_improve = 0

    print("Device:", device)
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_auc = evaluate_roc_auc(model, val_loader, device)

        saved_msg = ""
        if val_auc > best_auc:
            best_auc = val_auc
            Path(CKPT_PATH).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CKPT_PATH)
            saved_msg = " <-- saved best"

        print(
            f"Epoch {epoch:02d}/{args:epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val ROC-AUC: {val_auc:.4f}{saved_msg}"
        )

        if epochs_no_improve >= args.patience:
            print(f"Early stop at epoch {epoch:02d}")
            break

    print(f"Best Val ROC-AUC: {best_auc:.4f} | Checkpoint: {CKPT_PATH}")