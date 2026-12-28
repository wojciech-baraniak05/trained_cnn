# %%
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import v2
from pathlib import Path

torch.manual_seed(1)
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "oxpet"
IMG_SIZE = 224
BATCH_SIZE = 32
CLASSES = ["kot", "pies"]
MEAN = [0.4553925944245745, 0.42140824064421484, 0.3738087259653711]
STD = [0.2719054442108341, 0.2642754248517149, 0.26814460294808284]
FILL = [int(m * 255) for m in MEAN]

# %%
train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomResizedCrop(IMG_SIZE, scale=(0.4, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.TrivialAugmentWide(fill=FILL),          
    v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.1),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
    v2.RandomErasing(p=0.25),
])
test_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize(256, antialias=True),
    v2.CenterCrop(IMG_SIZE),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])

# %%

def get_loaders(batch_size:int=32, 
                data_frac:float=1.0,
                val_frac:float=0.2, 
                seed:int=1, 
                num_workers:int=0, 
                download:bool=False, 
                skip_transformations= False, 
                pin_memory:bool=False,
                persistent_workers:bool=False):
    def make_ds(split, tf):
        return OxfordIIITPet(DATA_DIR, split=split, target_types="binary-category",
                             transform=tf, download=download)

    def take(indices):
        return indices[:max(1, int(data_frac * len(indices)))]

    if skip_transformations:
        train_full = make_ds("trainval", test_tf)
    else:
        train_full = make_ds("trainval", train_tf)
    
    val_full = make_ds("trainval", test_tf)
    test_full = make_ds("test", test_tf)

    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(train_full), generator=g).tolist()
    test_idx = torch.randperm(len(test_full), generator=g).tolist()
    n_val = int(val_frac * len(idx))

    train_ds = Subset(train_full, take(idx[n_val:]))
    val_ds = Subset(val_full, take(idx[:n_val]))
    test_ds = Subset(test_full, take(test_idx))


    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers),
        DataLoader(val_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers),
        DataLoader(test_ds, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers),
    )

def get_class_weights(train_loader, num_classes: int = 2) -> torch.Tensor:
    subset = train_loader.dataset                      # Subset
    all_labels = torch.tensor(subset.dataset._bin_labels)  # 0 = kot, 1 = pies
    labels = all_labels[subset.indices]                # training samples only
    counts = torch.bincount(labels, minlength=num_classes).float()
    return counts.sum() / (num_classes * counts)
# %% Redundant save
# oxpet_trainval = OxfordIIITPet("../data/raw/oxpet",split="trainval",target_types="binary-category", download=True)
# oxpet_test = OxfordIIITPet("../data/raw/oxpet",split="test",target_types="binary-category", download=True)
# cifar_train = CIFAR10("../data/raw/cifar", train=True, download=True)
# cifar_test = CIFAR10("../data/raw/cifar", train=False, download=True)



# train_dl, _, _ = get_loaders()
# x, y = next(iter(train_dl))
# x = x * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)

# fig, axes = plt.subplots(4, 4, figsize=(10, 10))
# for ax, img, label in zip(axes.flat, x, y):
#     ax.imshow(img.clamp(0, 1).permute(1, 2, 0))
#     ax.set_title(CLASSES[int(label)])
#     ax.axis("off")
# plt.show()

# %%
