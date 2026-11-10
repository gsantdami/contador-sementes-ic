"""Entrada/saída de imagens do verificador de germinação.

Implementação própria (e não import de ``src.image.loader``) para manter o
módulo desacoplado do contador protegido. Usa ``np.fromfile`` +
``cv2.imdecode`` para suportar caminhos com acentos no Windows.
"""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_bgr(path: Union[str, Path]) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Imagem não encontrada: {path}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Formato não suportado: {p.suffix}")
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Falha ao decodificar a imagem: {path}")
    return img


def save_image(path: Union[str, Path], image: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Falha ao codificar a imagem: {path}")
    buf.tofile(str(p))


def validate_bgr(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Entrada deve ser np.ndarray, recebido {type(image)}")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Imagem deve ser BGR uint8 com shape (H, W, 3)")
    if image.shape[0] < 32 or image.shape[1] < 32:
        raise ValueError("Imagem muito pequena para análise (< 32 px)")
    return image


def resize_to_max(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """Redimensiona para que o lado maior seja ``max_dim``. Retorna (imagem, escala)."""
    h, w = image.shape[:2]
    scale = max_dim / float(max(h, w))
    if abs(scale - 1.0) < 1e-6:
        return image.copy(), 1.0
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=interp), scale
