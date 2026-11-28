"""Gera folhas de rotulagem visual para as fotos de ``Ensaio piloto``.

Escaneia ``plantasComerciais-teste-germinacao/Ensaio piloto/`` (``48H`` e ``72H``),
deduplica arquivos idênticos por hash MD5 (registrando duplicatas em
``dataset/germination/ensaio_piloto_duplicates.csv``) e aplica um detector
permissivo de sementes escuras em discos de papel-filtro dentro de placas de Petri.

Saídas:
* ``results/labeling/ensaio_piloto/<timepoint>_<stem>_overview.jpg``
* ``results/labeling/ensaio_piloto/<timepoint>_<stem>_crops.jpg``
* ``results/labeling/ensaio_piloto/candidates.csv``
* ``dataset/germination/ensaio_piloto_duplicates.csv``

Uso: python -m experiments.labeling.make_pilot_sheets
"""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from src.germination.io import load_bgr, save_image

PILOT_ROOT = Path("plantasComerciais-teste-germinacao/Ensaio piloto")
OUT_DIR = Path("results/labeling/ensaio_piloto")
DUPLICATES_OUT = Path("dataset/germination/ensaio_piloto_duplicates.csv")

MIN_DISC_FRACTION = 0.03
DARK_THRESHOLD = 35
MAX_SEED_GRAY = 145
MIN_AREA = 20
MAX_AREA = 6000
MAX_CANDIDATES = 30
CROP = 120
ZOOM = 3
COLS = 5


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect_canonical_images():
    """Retorna (lista_canonica, lista_duplicatas) ordenadas por pasta e nome."""
    all_files = sorted(
        p for p in PILOT_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    # Processar nomes sem " (1)" primeiro para escolhê-los como canônicos
    ordered_for_dedup = sorted(all_files, key=lambda p: ("(" in p.name, p.as_posix()))
    seen_hashes: dict[str, Path] = {}
    canonical = []
    duplicates = []
    for path in ordered_for_dedup:
        digest = md5_of(path)
        if digest in seen_hashes:
            duplicates.append({
                "duplicate_image": path.as_posix(),
                "canonical_image": seen_hashes[digest].as_posix(),
                "md5": digest,
            })
        else:
            seen_hashes[digest] = path
            canonical.append(path)
    canonical.sort(key=lambda p: (p.parent.name, p.name))
    duplicates.sort(key=lambda d: d["duplicate_image"])
    return canonical, duplicates


def detect_paper_roi_discs(bgr: np.ndarray):
    """Segmenta discos brancos/rosados de papel-filtro e preenche buracos internos."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    paper = ((hsv[:, :, 1] < 115) & (hsv[:, :, 2] > 110)).astype(np.uint8) * 255
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, k15)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, k15)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(paper, connectivity=8)
    roi = np.zeros_like(paper)
    n_discs = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_DISC_FRACTION * h * w:
            roi[lab == i] = 255
            n_discs += 1

    cnts, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_filled = np.zeros_like(roi)
    cv2.drawContours(roi_filled, cnts, -1, 255, cv2.FILLED)
    roi_inner = cv2.erode(
        roi_filled,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    return roi_inner, n_discs


def detect_candidates(bgr: np.ndarray):
    """Detecta candidatos escuros sobre os discos de papel-filtro."""
    roi_inner, n_discs = detect_paper_roi_discs(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    dark = bg.astype(np.int16) - gray.astype(np.int16)
    mask = ((dark > DARK_THRESHOLD) & (gray < MAX_SEED_GRAY) & (roi_inner > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if MIN_AREA <= area <= MAX_AREA:
            x, y, w, h = stats[i, :4]
            peak_dark = float(dark[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].max())
            out.append((peak_dark * np.sqrt(area), float(cents[i][0]), float(cents[i][1]), area))

    out.sort(reverse=True)
    out = out[:MAX_CANDIDATES]
    out.sort(key=lambda c: (round(c[2] / 140), c[1]))
    return out, n_discs


def render_overview(bgr: np.ndarray, cands) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    for x in range(0, w, 100):
        cv2.line(img, (x, 0), (x, h), (200, 200, 200), 1)
        cv2.putText(img, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1)
    for y in range(0, h, 100):
        cv2.line(img, (0, y), (w, y), (200, 200, 200), 1)
        cv2.putText(img, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70, 70, 70), 1)
    for k, (_, cx, cy, _) in enumerate(cands, 1):
        c = (int(round(cx)), int(round(cy)))
        cv2.circle(img, c, 15, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, str(k), (c[0] + 13, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, str(k), (c[0] + 13, c[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 1, cv2.LINE_AA)
    return img


def render_crops(bgr: np.ndarray, cands) -> np.ndarray:
    pad = cv2.copyMakeBorder(bgr, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    tiles = []
    for k, (_, cx, cy, _) in enumerate(cands, 1):
        x, y = int(round(cx)) + CROP, int(round(cy)) + CROP
        t = pad[y - CROP // 2:y + CROP // 2, x - CROP // 2:x + CROP // 2]
        t = cv2.resize(t, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(t, (0, 0), (54, 28), (255, 255, 255), cv2.FILLED)
        cv2.rectangle(t, (0, 0), (54, 28), (0, 0, 0), 1)
        cv2.putText(t, str(k), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        m = t.shape[0] // 2
        cv2.drawMarker(t, (m, m), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
        tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    if not tiles:
        return np.full((60, 400, 3), 255, np.uint8)
    while len(tiles) % COLS:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DUPLICATES_OUT.parent.mkdir(parents=True, exist_ok=True)

    canonical, duplicates = collect_canonical_images()
    with DUPLICATES_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["duplicate_image", "canonical_image", "md5"])
        w.writeheader()
        w.writerows(duplicates)

    all_cands = []
    zero_discs = []
    zero_cands = []
    for path in canonical:
        timepoint = path.parent.name
        bgr = load_bgr(path)
        cands, n_discs = detect_candidates(bgr)
        if n_discs == 0:
            zero_discs.append(f"{timepoint}/{path.name}")
        if not cands:
            zero_cands.append(f"{timepoint}/{path.name}")

        prefix = f"{timepoint}_{path.stem}"
        save_image(OUT_DIR / f"{prefix}_overview.jpg", render_overview(bgr, cands))
        save_image(OUT_DIR / f"{prefix}_crops.jpg", render_crops(bgr, cands))

        for k, (_, cx, cy, area) in enumerate(cands, 1):
            all_cands.append({
                "timepoint": timepoint,
                "image": path.name,
                "rel_path": path.as_posix(),
                "candidate": k,
                "x": round(cx),
                "y": round(cy),
                "area": area,
            })

    with (OUT_DIR / "candidates.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["timepoint", "image", "rel_path", "candidate", "x", "y", "area"])
        w.writeheader()
        w.writerows(all_cands)

    print(
        f"Processadas {len(canonical)} fotos únicas ({len(duplicates)} duplicatas em {DUPLICATES_OUT}), "
        f"{len(all_cands)} candidatos em {OUT_DIR / 'candidates.csv'}."
    )
    print(f"Discos=0: {len(zero_discs)} {zero_discs}; Candidatos=0: {len(zero_cands)} {zero_cands}")


if __name__ == "__main__":
    main()
