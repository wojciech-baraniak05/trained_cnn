# %%

from models import CatDogConvNet
import torch
from torchvision.transforms import v2
from PIL import Image
from pathlib import Path
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" 
CKPT_PATH = DATA_PATH / "models" / "best_conv_net_Optimized_Training.pt"
DEMO_IMGS = DATA_PATH / "demo"
IMG_SIZE = 224
CLASSES = ["kot", "pies"]
MEAN = [0.4553925944245745, 0.42140824064421484, 0.3738087259653711]
STD = [0.2719054442108341, 0.2642754248517149, 0.26814460294808284]
test_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize(256, antialias=True),
    v2.CenterCrop(IMG_SIZE),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
# %%
paths = sorted(Path(DEMO_IMGS).glob("*.png"))
print(paths)
img_list = [Image.open(path).convert("RGB") for path in paths]
img_list[9]

# %%
net = CatDogConvNet()

ckpt = torch.load(CKPT_PATH, map_location=device)
net.load_state_dict(ckpt["model"])
net.to(device)
net.eval()
# %%
batch = torch.stack([test_tf(img) for img in img_list]).to(device)
print(batch.shape)
# %%
noise = torch.rand((1,3,244,244)).to(device)
pred =torch.sigmoid(net(noise)) 
print(pred > 0.5)
print(f"class - {CLASSES[int(pred>0.5)]}")
# %%
with torch.inference_mode():
    output = net(batch,)
print(output.shape)

# %%
import matplotlib.pyplot as plt

p_dog = torch.sigmoid(output).flatten().cpu()

fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for ax in axes.flat:
    ax.axis("off")

for ax, img, p in zip(axes.flat, img_list, p_dog.tolist()):
    k = int(p > 0.5)
    conf = p if k == 1 else 1 - p
    ax.imshow(img)
    ax.set_title(f"{CLASSES[k]} ({conf:.1%})")

fig.tight_layout()
plt.show()
# %%
