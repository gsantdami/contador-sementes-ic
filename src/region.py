"""Seleciona e valida uma região retangular da imagem."""

import cv2
import numpy as np


def select_region(original):
    """Converte a seleção feita na prévia para as coordenadas da foto original."""
    h, w = original.shape[:2]
    scale = min(1, 1000 / w, 700 / h)
    preview = cv2.resize(original, (max(1, round(w*scale)), max(1, round(h*scale))),
                         interpolation=cv2.INTER_AREA)
    title = "Arraste a regiao | Enter confirma | C cancela"
    try:
        x, y, width, height = cv2.selectROI(title, preview)
    finally:
        cv2.destroyWindow(title)
    if width == 0 or height == 0:
        return None
    ph, pw = preview.shape[:2]
    left, top = int(np.floor(x*w/pw)), int(np.floor(y*h/ph))
    right, bottom = int(np.ceil((x+width)*w/pw)), int(np.ceil((y+height)*h/ph))
    return [left, top, right-left, bottom-top]


def add_region_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "LARGURA", "ALTURA"),
                       help="Delimitar uma área em pixels da imagem original")
    group.add_argument("--select-roi", action="store_true", help="Selecionar a área com o mouse")


def validate_region(image, roi):
    h, w = image.shape[:2]
    x, y, width, height = roi
    if min(x, y) < 0 or min(width, height) <= 0 or x + width > w or y + height > h:
        raise ValueError(f"ROI fora da imagem de {w} × {h} pixels.")
