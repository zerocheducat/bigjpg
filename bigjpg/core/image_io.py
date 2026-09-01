from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"} and image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    ext = suffix if suffix else ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError(f"Unable to encode image as {ext}")
    encoded.tofile(str(path))


def cv_to_pil(image: np.ndarray) -> Image.Image:
    if image.ndim == 2:
        return Image.fromarray(image).convert("RGB")
    if image.shape[2] == 4:
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        return Image.fromarray(rgba).convert("RGB")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
