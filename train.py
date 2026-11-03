"""Trains AudioCNN on ESC-50 with honest splits.

Folds 1-3 train, fold 4 picks the best epoch, fold 5 is touched once at the
end for the reported test accuracy.

    modal run train.py              # full run
    modal run train.py --epochs 3   # smoke test
"""

import json
from datetime import datetime
from pathlib import Path

import modal
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio.transforms as T
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from audio import CLIP_SAMPLES, SAMPLE_RATE, LogMel, augment, fit_length
from model import AudioCNN

app = modal.App(name="WhatsThisSound")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(["wget", "unzip", "libsndfile1"])
    .uv_pip_install(requirements=["requirements.txt"])
    .run_commands(
        [
            "cd /tmp && wget -q https://github.com/karolpiczak/ESC-50/archive/master.zip -O esc50.zip",
            "cd /tmp && unzip -q esc50.zip",
            "mkdir -p /opt/esc50-data",
            "cp -r /tmp/ESC-50-master/* /opt/esc50-data/",
            "rm -rf /tmp/ESC-50-master /tmp/esc50.zip",
        ]
    )
    .add_local_python_source("model", "audio")
)

model_volume = modal.Volume.from_name("esc-model", create_if_missing=True)

TRAIN_FOLDS = {1, 2, 3}
VAL_FOLD = 4
TEST_FOLD = 5


class ESC50(Dataset):
    def __init__(self, root: Path, folds: set[int], train: bool):
        meta = pd.read_csv(root / "meta" / "esc50.csv")
        self.classes = sorted(meta["category"].unique())
        index = {c: i for i, c in enumerate(self.classes)}
        self.rows = meta[meta["fold"].isin(folds)].reset_index(drop=True)
        self.labels = self.rows["category"].map(index).tolist()
        self.root = root
        self.train = train
        self.to_mel = LogMel()
        self.spec_augment = nn.Sequential(T.FrequencyMasking(30), T.TimeMasking(80))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        data, sr = sf.read(self.root / "audio" / self.rows.loc[i, "filename"], dtype="float32")
        assert sr == SAMPLE_RATE, f"unexpected sample rate {sr}"
        if data.ndim > 1:
            data = data.mean(axis=1)
        wave = fit_length(torch.from_numpy(data).unsqueeze(0), CLIP_SAMPLES)
        if self.train:
            wave = augment(wave)
        spec = self.to_mel(wave)
        if self.train:
            spec = self.spec_augment(spec)
        return spec, self.labels[i]


def mixup(x, y):
    lam = float(np.random.beta(0.2, 0.2))
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[perm], y, y[perm], lam


def evaluate(model, loader, device):
    model.eval()
    correct = top3 = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            correct += (out.argmax(1) == y).sum().item()
            top3 += (out.topk(3, dim=1).indices == y[:, None]).any(1).sum().item()
            total += y.size(0)
    return correct / total, top3 / total


@app.function(image=image, volumes={"/models": model_volume}, gpu="A10G", timeout=3 * 3600)
def train(epochs: int = 100, run_name: str = ""):
    stamp = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(f"/models/tensorboard_logs/run_{stamp}")
    root = Path("/opt/esc50-data")

    train_ds = ESC50(root, TRAIN_FOLDS, train=True)
    val_ds = ESC50(root, {VAL_FOLD}, train=False)
    test_ds = ESC50(root, {TEST_FOLD}, train=False)
    print(f"train {len(train_ds)} · val {len(val_ds)} · test {len(test_ds)}")

    kw = dict(batch_size=64, num_workers=4, pin_memory=True)
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, **kw)
    test_dl = DataLoader(test_ds, **kw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioCNN(num_classes=len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=2e-3, epochs=epochs, steps_per_epoch=len(train_dl), pct_start=0.1)

    best_val, best_path = 0.0, f"/models/candidate_{stamp}.pth"
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, y in tqdm(train_dl, desc=f"epoch {epoch + 1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            if np.random.random() > 0.5:
                x, ya, yb, lam = mixup(x, y)
                out = model(x)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
            else:
                loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()

        val_acc, val_top3 = evaluate(model, val_dl, device)
        writer.add_scalar("loss/train", running / len(train_dl), epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        writer.add_scalar("top3/val", val_top3, epoch)
        print(f"epoch {epoch + 1}: loss {running / len(train_dl):.4f} · val {val_acc:.2%} · val top3 {val_top3:.2%}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": train_ds.classes,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "preprocess": "logmel-norm-v2",
                },
                best_path,
            )

    # Fold 5 is used exactly once, on the epoch fold 4 picked.
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_top3 = evaluate(model, test_dl, device)
    metrics = {
        "run": stamp,
        "epochs": epochs,
        "best_epoch": ckpt["epoch"] + 1,
        "val_accuracy": round(ckpt["val_accuracy"], 4),
        "test_accuracy": round(test_acc, 4),
        "test_top3": round(test_top3, 4),
        "splits": "train folds 1-3, select on fold 4, test on fold 5",
    }
    ckpt["test_accuracy"] = test_acc
    torch.save(ckpt, best_path)
    Path(f"/models/metrics_{stamp}.json").write_text(json.dumps(metrics, indent=2))
    model_volume.commit()
    writer.close()
    print(json.dumps(metrics, indent=2))
    return metrics


@app.function(image=image, volumes={"/models": model_volume})
def promote(run_name: str):
    """Makes a finished run the model the endpoint serves."""
    import shutil

    shutil.copy(f"/models/candidate_{run_name}.pth", "/models/best_model.pth")
    model_volume.commit()
    return f"promoted {run_name}"


@app.local_entrypoint()
def main(epochs: int = 100, run_name: str = ""):
    print(train.remote(epochs=epochs, run_name=run_name))
