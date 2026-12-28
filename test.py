import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = ["kot", "pies"]
sess = ort.InferenceSession("data/exported/resnet2.onnx")

def preprocess(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.BILINEAR)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    img = img.crop((l, t, l + 224, t + 224))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)  # HWC -> CHW

x = np.stack([preprocess("data/demo/cat5.png")])          
p_dog = sess.run(["prob"], {"image": x})[0][:, 0]
for p in p_dog:
    print(CLASSES[int(p > 0.5)], f"{max(p, 1 - p):.1%}")