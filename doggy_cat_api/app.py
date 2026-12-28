import io
from enum import StrEnum
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pydantic import BaseModel

MODEL_DIR = Path(__file__).resolve().parent / "model"

RESIZE = 256
CROP = 224

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000
MAX_ASPECT_RATIO = 10


class ModelName(StrEnum):
    """Each value is the name of a file in model/, without .onnx."""

    cnn2 = "cnn2"
    resnet2 = "resnet2"


class Prediction(BaseModel):
    model: ModelName
    label: str
    probability: float
    probabilities: dict[str, float]


def load_model(path: Path) -> ort.InferenceSession:
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    image, prob = session.get_inputs()[0], session.get_outputs()[0]
    if image.type != "tensor(uint8)" or image.shape[1:] != [3, CROP, CROP] or prob.shape[1:] != [1]:
        raise ValueError(
            f"{path.name}: expected uint8 [batch, 3, {CROP}, {CROP}] -> [batch, 1], "
            f"got {image.type} {image.shape} -> {prob.shape}"
        )
    return session


def check_dimensions(width: int, height: int) -> None:
    if width * height > MAX_PIXELS:
        raise HTTPException(413, f"Image is larger than {MAX_PIXELS // 1_000_000} megapixels")
    # A very thin image would become enormous once its shorter side is scaled to RESIZE
    if max(width, height) > MAX_ASPECT_RATIO * min(width, height):
        raise HTTPException(400, f"Image aspect ratio is above {MAX_ASPECT_RATIO}:1")


def resize_and_crop(img: Image.Image) -> Image.Image:
    width, height = img.size
    short = min(width, height)
    width, height = width * RESIZE // short, height * RESIZE // short
    img = img.resize((width, height), Image.Resampling.BILINEAR)

    left, top = round((width - CROP) / 2), round((height - CROP) / 2)
    return img.crop((left, top, left + CROP, top + CROP))


def preprocess(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data))  # reads the header only
        check_dimensions(*img.size)
        img = ImageOps.exif_transpose(img).convert("RGB")  # phones store rotation in EXIF
    except Image.DecompressionBombError:
        raise HTTPException(413, "Image has too many pixels")
    except (OSError, SyntaxError, ValueError):  # Pillow raises any of these for broken files
        raise HTTPException(400, "Not a valid image")

    pixels = np.asarray(resize_and_crop(img))
    return pixels.transpose(2, 0, 1)[np.newaxis]  # HWC -> 1CHW


sessions = {name: load_model(MODEL_DIR / f"{name}.onnx") for name in ModelName}

app = FastAPI(title="Doggy Cat API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://wojciech-baraniak05.github.io", "http://localhost:8000"],  # origin only: no /repo path
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "models": list(sessions)}


@app.post("/predict")
def predict(file: UploadFile, model: ModelName = ModelName.cnn2) -> Prediction:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_BYTES // 1024 // 1024} MB")

    output = sessions[model].run(["prob"], {"image": preprocess(data)})[0]
    p_dog = np.asarray(output).item()  # shape [1, 1]: a single number

    return Prediction(
        model=model,
        label="dog" if p_dog > 0.5 else "cat",
        probability=max(p_dog, 1 - p_dog),
        probabilities={"cat": 1 - p_dog, "dog": p_dog},
    )
