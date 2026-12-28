from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import models
from export_wrapper import ExportWrapper

SAVE_DIR = Path(__file__).resolve().parent.parent / "data" / "models"
EXPORT_DIR = Path(__file__).resolve().parent.parent / "data" / "exported"


def verify(wrapped: torch.nn.Module, onnx_path: Path) -> None:
    sess = ort.InferenceSession(str(onnx_path))
    x = np.random.randint(0, 256, (4, 3, 224, 224), dtype=np.uint8)
    with torch.no_grad():
        ref = wrapped(torch.from_numpy(x)).numpy()
    out = sess.run(None, {"image": x})[0]
    print(f"shape: {out.shape}, max diff vs PyTorch: {np.abs(ref - out).max():.2e}") # pyright:ignore


def main(name: str):
    EXPORT_DIR.mkdir(exist_ok=True)

    cnn = models.CatDogConvNet() 
    ckpt = torch.load(SAVE_DIR / name, map_location="cpu")
    cnn.load_state_dict(ckpt["model"])
    wrapped = ExportWrapper(model=cnn).eval()

    # ONNX
    onnx_path = EXPORT_DIR / "cnn.onnx"
    # batch 2: torch.export traktuje wymiar o rozmiarze 1 jako stały
    dummy = torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8)
    batch = torch.export.Dim("batch")
    torch.onnx.export(
        wrapped, (dummy,), onnx_path,
        input_names=["image"], output_names=["prob"],
        dynamic_shapes={"x": {0: batch}},  # "x" = nazwa argumentu w ExportWrapper.forward
        external_data=False,               # wszystko w jednym pliku, bez cnn.onnx.data
    )
    verify(wrapped, onnx_path)


if __name__ == "__main__":
    main("best_conv_net_Optimized_Training.pt")
