# %% imports
import data_preprocessing
from typing import Any
import torch
import model
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
import matplotlib.pyplot as plt

SAVE_DIR = Path(__file__).resolve().parent.parent / "data" / "models" 
CKPT_PATH = SAVE_DIR / "best.pt"
LR = 1e-3
EPOCHS = 100
RESUME = True


train_dl, val_dl, test_dl = data_preprocessing.get_loaders(data_frac=1.0,batch_size=64, val_frac=0.15, num_workers=0, skip_transformations=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = model.CatDogConvNet().to(device)
criterion = nn.BCEWithLogitsLoss()  # model zwraca logity, bez sigmoida
optimizer = optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, factor=0.3, patience=8)

def run_epoch(loader, train):
    net.train(train)
    total_loss, correct, n = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float().view(-1, 1)

            logits = net(inputs)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            correct += ((logits > 0).float() == labels).sum().item()
            n += inputs.size(0)

    return total_loss / n, correct / n

start_epoch, best_val_loss = 0, float("inf")
if RESUME:
    ckpt = torch.load(CKPT_PATH, map_location=device)
    net.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])  # also restores the old LR
    scheduler.load_state_dict(ckpt["scheduler"])
    best_val_loss = ckpt["best_val_loss"]
    start_epoch = ckpt["epoch"] + 1

# %%

train_l, val_l, e = [], [], []
for epoch in range(start_epoch, EPOCHS):
    train_loss, train_acc = run_epoch(train_dl, train=True)
    val_loss, val_acc = run_epoch(val_dl, train=False)
    scheduler.step(val_loss)

    train_l.append(train_loss)
    val_l.append(val_loss)
    e.append(epoch)

    if val_loss < best_val_loss:
        best_val_loss = val_loss  # update first, then save
        torch.save({
            "epoch": epoch,
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
        }, CKPT_PATH)
        print(f"best loss: {val_loss:.4f}")

    print(f"[{epoch}/{EPOCHS}] lr {optimizer.param_groups[0]['lr']:.1e} | "
          f"train {train_loss:.4f}, acc {train_acc:.3f} | "
          f"val {val_loss:.4f}, acc {val_acc:.3f}")

# %% plot
plt.plot(e, train_l, label="train")
plt.plot(e, val_l, label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()

# %% final test: run once, when you've finished tuning
net.load_state_dict(torch.load(CKPT_PATH, map_location=device)["model"])
test_loss, test_acc = run_epoch(test_dl, train=False)
print(f"test loss {test_loss:.4f}, acc {test_acc:.3f}")