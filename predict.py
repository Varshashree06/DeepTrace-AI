"""Image validation, training-matched preprocessing and inference."""
import io

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

FACE_MARGIN, THRESHOLD = 0.35, 0.4


def read_image(data):
    """Validate uploaded bytes and return (RGB image, properties)."""
    try:
        img = Image.open(io.BytesIO(data))
        fmt, mode, (w, h) = img.format, img.mode, img.size
        if fmt not in ("JPEG", "PNG", "MPO"):
            raise ValueError("Only JPG, JPEG and PNG images are supported.")
        if w * h > 40_000_000 or min(w, h) < 64:
            raise ValueError("Image must be at least 64 px per side and at most 40 megapixels.")
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("This file is damaged or is not a readable image.") from exc
    props = {"Format": "JPEG" if fmt == "MPO" else fmt, "Dimensions": f"{rgb.width} × {rgb.height} px",
             "File size": f"{len(data) / 1024:.1f} KB", "Colour mode": mode}
    return rgb, props


def face_crop(img, size=224):
    """Same Haar detection, square 35% margin crop and INTER_AREA resize used to build the training set."""
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV face detector could not be loaded. Reinstall opencv-python-headless.")
    bgr = np.ascontiguousarray(np.asarray(img)[:, :, ::-1])
    H, W = bgr.shape[:2]
    scale = min(1.0, 640 / max(H, W))
    small = cv2.resize(bgr, (int(W * scale), int(H * scale))) if scale < 1 else bgr
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    m = int(40 * scale) + 1
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(m, m))
    found = len(faces) > 0
    if found:
        x, y, w, h = (int(v / scale) for v in max(faces, key=lambda b: b[2] * b[3]))
        side = max(32, min(int(max(w, h) * (1 + 2 * FACE_MARGIN)), H, W))
        x0 = min(max(int(round(x + w / 2 - side / 2)), 0), W - side)
        y0 = min(max(int(round(y + h / 2 - side / 2)), 0), H - side)
    else:  # training fallback: centre square
        side = min(H, W)
        x0, y0 = (W - side) // 2, (H - side) // 2
    crop = cv2.resize(bgr[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), found


def to_tensor(img, config, device):
    tf = transforms.Compose([transforms.Resize((config["img_size"],) * 2), transforms.ToTensor(),
                             transforms.Normalize(config["mean"], config["std"])])
    return tf(img).unsqueeze(0).to(device)

'''
def predict(model, tensor):
    """Single logit, so sigmoid (not softmax). Label mapping: REAL=0, FAKE=1."""
    model.eval()
    with torch.inference_mode():
        fake = torch.sigmoid(model(tensor)).item()
    return {"label": "FAKE" if fake >= THRESHOLD else "REAL", "fake": fake, "real": 1 - fake}
'''

def predict(model, tensor):
    """Single logit, so sigmoid (not softmax). Label mapping: REAL=0, FAKE=1."""
    model.eval()
    with torch.inference_mode():
        fake = torch.sigmoid(model(tensor)).item()

    real = 1 - fake

    label = "FAKE" if fake >= THRESHOLD else "REAL"

    return {
        "label": label,
        "fake": fake,
        "real": real
    }
