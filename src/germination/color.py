"""Mapas de diferença em relação ao fundo local do papel.

Justificativa: o papel germitest apresenta gradientes de iluminação, manchas
de umidade e dobras. Em vez de limiarizar a intensidade absoluta, estima-se o
fundo local (mediana com janela grande, por canal Lab) e mede-se o quanto
cada pixel difere desse fundo:

* ``darkness``  = max(0, L_fundo - L)   -> sementes escuras;
* ``lightness`` = max(0, L - L_fundo)   -> objetos mais claros (cartão);
* ``chroma``    = ||(a,b) - (a,b)_fundo|| -> radículas/coleóptilos amarelados,
  cotilédones verdes e sementes coloridas. O papel é quase acromático, então
  a textura/dobras do papel quase não aparecem neste mapa.

Unidades: CIELAB em ponto flutuante (L* em 0..100; a*, b* aproximadamente
-128..127). O Lab de 8 bits foi descartado porque a quantização (passos de 1
em a/b) apagava radículas esbranquiçadas, cuja diferença de cor para o papel
é de apenas 2 a 6 unidades. O ``chroma`` é suavizado (Gaussiana, sigma=1)
para reduzir ruído de pixel e blocos de compressão JPEG.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DifferenceMaps:
    darkness: np.ndarray
    lightness: np.ndarray
    chroma: np.ndarray
    background_l: np.ndarray
    greenness: np.ndarray = None
    yellowness: np.ndarray = None


def _odd(k: int) -> int:
    k = max(3, int(k))
    return k if k % 2 == 1 else k + 1


def _median_float(channel: np.ndarray, k: int, offset: float, scale: float) -> np.ndarray:
    """Mediana de canal float via uint8 escalado (cv2.medianBlur exige uint8 p/ k > 5)."""
    u = np.clip((channel + offset) * scale, 0, 255).astype(np.uint8)
    return cv2.medianBlur(u, k).astype(np.float32) / scale - offset


def compute_difference_maps(
    bgr: np.ndarray, background_kernel: int = 61, chroma_sigma: float = 1.0
) -> DifferenceMaps:
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    k = _odd(background_kernel)
    bg_l = _median_float(lab[..., 0], k, 0.0, 2.55)     # resolução 0.4 L*
    bg_a = _median_float(lab[..., 1], k, 32.0, 4.0)     # resolução 0.25 (faixa -32..32)
    bg_b = _median_float(lab[..., 2], k, 32.0, 4.0)
    d_l = bg_l - lab[..., 0]
    darkness = np.clip(d_l, 0, None)
    lightness = np.clip(-d_l, 0, None)
    da = lab[..., 1] - bg_a
    db = lab[..., 2] - bg_b
    chroma = np.sqrt(da ** 2 + db ** 2)
    greenness = np.clip(-da, 0, None)
    yellowness = np.clip(db, 0, None)
    if chroma_sigma > 0:
        chroma = cv2.GaussianBlur(chroma, (0, 0), chroma_sigma)
        greenness = cv2.GaussianBlur(greenness, (0, 0), chroma_sigma)
        yellowness = cv2.GaussianBlur(yellowness, (0, 0), chroma_sigma)
    return DifferenceMaps(
        darkness=darkness,
        lightness=lightness,
        chroma=chroma,
        background_l=bg_l,
        greenness=greenness,
        yellowness=yellowness,
    )
