# %%
"""używany ResNet2 - model ze stałą architekturą, zbyt duży, wyniki nie są dużo lepsze"""
import torch
import torch.nn as nn

from gpu_data import GPULoader
import models
from data_preprocessing import get_loaders, get_class_weights
from train_model import train_model, run_epoch, plot_history

# %%
if __name__ == "__main__":
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    train_dl, val_dl, test_dl = get_loaders(
        data_frac=1.0, batch_size=64, val_frac=0.15,
        num_workers=12, pin_memory=True, persistent_workers=True,
        skip_transformations=True # normalnie transformacje robią się na CPU i GPU czeka
    )

    w = get_class_weights(train_dl).to(device)
    train_dl = GPULoader(train_dl)
    val_dl = [(x.to(device), y.to(device)) for x, y in val_dl]

    criterion = nn.BCEWithLogitsLoss(pos_weight=w[1] / w[0])
    model = models.CatDogResNet2()
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))

# %%
if __name__ == "__main__":
    history = train_model(model, f"resnet2_Optimized_Training",
                          train_dl, val_dl, criterion, device,
                          epochs=150, lr=0.0005, resume=False)
    plot_history(history, f"resnet2")

# %%
