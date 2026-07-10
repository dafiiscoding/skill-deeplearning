"""train_pytorch.py — MLP binary classification bang PyTorch (manual training loop).

Phu: Dataset/DataLoader, nn.Module (BatchNorm+Dropout), training loop tay (forward/backward/step),
device, validation, save/load + inference. Xuat results/pytorch.json.
Chay: python pytorch/train_pytorch.py
"""
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EPOCHS, BATCH, LR = 15, 128, 1e-3
torch.manual_seed(0)
np.random.seed(0)


def load(name):
    arr = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1, dtype=np.float32)
    return arr[:, :-1], arr[:, -1:]


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1),  # logits (sigmoid o BCEWithLogits / inference)
        )

    def forward(self, x):
        return self.net(x)


def main():
    RESULTS.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr, ytr = load("train")
    Xte, yte = load("test")
    d = Xtr.shape[1]

    train_dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                          batch_size=BATCH, shuffle=True)
    Xte_t, yte_t = torch.tensor(Xte).to(device), torch.tensor(yte).to(device)

    model = MLP(d).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)   # forward
            loss.backward()                 # autograd
            opt.step()                      # update
    train_time = time.perf_counter() - t0

    # validation + inference
    model.eval()
    with torch.no_grad():
        logits = model(Xte_t)
        test_loss = float(loss_fn(logits, yte_t))
        pred = (torch.sigmoid(logits) > 0.5).float()
        acc = float((pred == yte_t).float().mean())

    # save + reload (chung minh save/load)
    ckpt = RESULTS / "pytorch_model.pt"
    torch.save(model.state_dict(), ckpt)
    reloaded = MLP(d).to(device)
    reloaded.load_state_dict(torch.load(ckpt))
    reloaded.eval()
    with torch.no_grad():
        acc_reload = float(((torch.sigmoid(reloaded(Xte_t)) > 0.5).float() == yte_t).float().mean())

    metrics = {
        "framework": "PyTorch",
        "version": torch.__version__,
        "device": str(device),
        "epochs": EPOCHS,
        "n_params": sum(p.numel() for p in model.parameters()),
        "test_accuracy": round(acc, 4),
        "test_loss": round(test_loss, 4),
        "acc_after_reload": round(acc_reload, 4),
        "train_time_sec": round(train_time, 2),
        "api_style": "manual training loop (zero_grad/backward/step) + DataLoader",
    }
    (RESULTS / "pytorch.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
