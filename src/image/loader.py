"""Carrega e salva imagens de sementes."""

from pathlib import Path
from typing import Union
import cv2
import numpy as np


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Carrega a imagem do caminho indicado no formato BGR."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    try:
        raw_data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
    except Exception as e:
        raise ValueError(f"Failed to read image file {image_path}: {e}") from e

    if image is None:
        raise ValueError(
            f"Failed to decode image from path: {image_path}. "
            "File may be corrupted or in an unsupported format."
        )

    return image


def save_image(output_path: Union[str, Path], image: np.ndarray) -> bool:
    """Salva a imagem e cria a pasta de destino quando necessário."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError(f"Could not encode image with extension {ext}")

    with open(path, "wb") as f:
        f.write(encoded.tobytes())

    return True
