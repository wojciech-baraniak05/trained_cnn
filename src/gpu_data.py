import torch
import kornia.augmentation as K
from data_preprocessing import MEAN, STD

mean, std = torch.tensor(MEAN), torch.tensor(STD)
augment = torch.nn.Sequential(
    K.Denormalize(mean, std),
    K.RandomResizedCrop((224, 224), scale=(0.4, 1.0)),
    K.RandomHorizontalFlip(),
    K.RandomRotation(15.0),
    K.ColorJiggle(0.3, 0.3, 0.3),
    K.Normalize(mean, std),
    K.RandomErasing(p=0.25),
)

class GPULoader:
    def __init__(self, loader, batch_size=64, device="cuda"):
        batches = [(x.to(device), y.to(device)) for x, y in loader]
        self.x = torch.cat([x for x, _ in batches])
        self.y = torch.cat([y for _, y in batches])
        self.batch_size = batch_size

    def __iter__(self):
        order = torch.randperm(len(self.x), device=self.x.device)
        for i in order.split(self.batch_size):
            if len(i) == self.batch_size:
                with torch.no_grad():
                    x = augment(self.x[i])
                yield x, self.y[i]