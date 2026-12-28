# %% imports
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import models
from data_preprocessing import get_loaders, get_class_weights

SAVE_DIR = Path(__file__).resolve().parent.parent / "data" / "models"


# %% functions
def run_epoch(model, loader, criterion, device, optimizer=None):
    """Trenuje, jeśli podano optimizer; w przeciwnym razie tylko ewaluuje."""
    train = optimizer is not None
    model.train(train)
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    n = 0

    with torch.set_grad_enabled(train):
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True, memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True).float().view(-1, 1)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            bs = inputs.size(0)
            total_loss += loss.detach() * bs
            correct += ((logits.detach() > 0) == (labels > 0.5)).sum()
            n += bs

    return (total_loss / n).item(), correct.item() / n

def train_model(
    model: nn.Module,
    model_name: str,
    train_dl,
    val_dl,
    criterion: nn.Module,
    device: torch.device,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    epochs: int = 100,
    patience: int | None=None,
    resume: bool = False
    ) -> dict[str, list]:
    """Trenuje model, zapisuje najlepszy checkpoint i wczytuje go na końcu."""
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = SAVE_DIR / f"best_{model_name}.pt"

    # model.to(device)
    # optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.to(device, memory_format=torch.channels_last) #pyright: ignore
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
    model.compile()
        
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epochs, eta_min=1e-6)

    start_epoch, best_val_loss, bad_epochs = 0, float("inf"), 0

    if resume:
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        best_val_loss = ckpt["best_val_loss"]
        start_epoch = ckpt["epoch"] + 1

    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(start_epoch, epochs):
        lr_now = optimizer.param_groups[0]["lr"]   # LR used in this epoch
        train_loss, train_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        for key, value in zip(history, (epoch, train_loss, val_loss, train_acc, val_acc)):
            history[key].append(value)

        print(f"[{epoch + 1}/{epochs}] lr {lr_now:.1e} | "
              f"train {train_loss:.4f}, acc {train_acc:.3f} | "
              f"val {val_loss:.4f}, acc {val_acc:.3f}")

        if val_loss < best_val_loss:
            best_val_loss, bad_epochs = val_loss, 0
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
            }, ckpt_path)
            print("  saved new best")
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                print(f"early stopping: no improvement for {patience} epochs")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    return history


def plot_history(history: dict[str, list], title: str = "") -> None:
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in ((ax_loss, "loss"), (ax_acc, "acc")):
        ax.plot(history["epoch"], history[f"train_{metric}"], label="train")
        ax.plot(history["epoch"], history[f"val_{metric}"], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.legend()
    fig.suptitle(title)
    plt.show()

