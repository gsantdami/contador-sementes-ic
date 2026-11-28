"""Compila os rótulos visuais preliminares de ``Ensaio piloto`` e gera cartões de revisão.

Entradas:
* ``dataset/germination/ensaio_piloto_meta.csv``       — ``image,rel_path,timepoint,plate_label``
* ``results/labeling/ensaio_piloto/candidates.csv``    — ``timepoint,image,rel_path,candidate,x,y,area``
* ``dataset/germination/ensaio_piloto_labels_raw.csv`` — ``image,candidate,x,y,label,note``

Saídas:
* ``dataset/germination/ensaio_piloto_seed_labels.csv``
* ``dataset/germination/ensaio_piloto_manifest_counts.csv``
* ``results/labeling/ensaio_piloto/review/<timepoint>_<stem>_review.jpg``

Uso: python -m experiments.labeling.compile_pilot_labels
"""

import csv
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.germination.io import load_bgr, save_image

META_CSV = Path("dataset/germination/ensaio_piloto_meta.csv")
CANDS_CSV = Path("results/labeling/ensaio_piloto/candidates.csv")
RAW_CSV = Path("dataset/germination/ensaio_piloto_labels_raw.csv")
SEED_OUT = Path("dataset/germination/ensaio_piloto_seed_labels.csv")
MANIFEST_OUT = Path("dataset/germination/ensaio_piloto_manifest_counts.csv")
REVIEW_DIR = Path("results/labeling/ensaio_piloto/review")

SPLIT_SEED = 20261126
TEST_FRACTION = 0.30
SPECIES = "nao_informada"
LABEL_SOURCE = "manual_visual_preliminary"

COLORS = {
    "germinated": (0, 200, 0),
    "not_germinated": (0, 0, 230),
    "inconclusive": (0, 200, 255),
}
SHORT = {"germinated": "G", "not_germinated": "N", "inconclusive": "?"}


def normalize_plate_label(raw_label: str) -> str:
    text = unicodedata.normalize("NFKD", raw_label.strip())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.upper()
    text = re.sub(r"[\s\-]+", "_", text)
    text = re.sub(r"[^A-Z0-9_]", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def assign_original_ids_and_splits(meta_rows: list[dict]) -> dict[str, dict]:
    """Atribui ``original_id`` por tampa normalizada e faz split ~70/30 sem vazamento."""
    enriched = {}
    unique_groups = set()
    for row in meta_rows:
        image = row["image"].strip()
        timepoint = row["timepoint"].strip()
        stem = Path(image).stem
        raw_plate = row["plate_label"].strip()
        norm_plate = normalize_plate_label(raw_plate)
        if not raw_plate or raw_plate.lower() == "nao_visivel" or not norm_plate or norm_plate == "NAO_VISIVEL":
            plate_label = "nao_visivel"
            original_id = f"ensaio_piloto/sem_tampa/{timepoint}/{stem}"
        else:
            plate_label = norm_plate
            original_id = f"ensaio_piloto/{norm_plate}"
        unique_groups.add(original_id)
        enriched[image] = {
            "image": image,
            "rel_path": row["rel_path"].strip(),
            "timepoint": timepoint,
            "plate_label": plate_label,
            "original_id": original_id,
        }

    ordered_groups = sorted(unique_groups)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(ordered_groups)
    n_test = max(1, round(TEST_FRACTION * len(ordered_groups))) if len(ordered_groups) >= 2 else 0
    test_groups = set(ordered_groups[:n_test])
    for info in enriched.values():
        info["split"] = "test" if info["original_id"] in test_groups else "development"
    return enriched


def render_review_card(path: Path, meta: dict, items: list[dict], counts: Counter) -> None:
    bgr = load_bgr(path)
    vis = bgr.copy()
    for idx, s in enumerate(items, 1):
        c = COLORS[s["status"]]
        pt = (s["x"], s["y"])
        cv2.circle(vis, pt, 18, c, 2, cv2.LINE_AA)
        tag = f"{idx}{SHORT[s['status']]}"
        cv2.putText(vis, tag, (pt[0] + 16, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (pt[0] + 16, pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)

    header = (
        f"{meta['timepoint']} | {path.name} | {meta['plate_label']} | split={meta['split']} | "
        f"G={counts['germinated']} N={counts['not_germinated']} ?={counts['inconclusive']}"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (0, 0, 0), cv2.FILLED)
    cv2.putText(vis, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    crop, zoom, cols = 120, 2, 6
    pad = cv2.copyMakeBorder(bgr, crop, crop, crop, crop, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    tiles = []
    for idx, s in enumerate(items, 1):
        x, y = s["x"] + crop, s["y"] + crop
        t = pad[y - crop // 2:y + crop // 2, x - crop // 2:x + crop // 2]
        t = cv2.resize(t, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        c = COLORS[s["status"]]
        cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), c, 3)
        cv2.rectangle(t, (0, 0), (70, 24), (0, 0, 0), cv2.FILLED)
        cv2.putText(t, f"{idx}{SHORT[s['status']]}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
        tiles.append(t)

    if tiles:
        while len(tiles) % cols:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        w = vis.shape[1]
        grid = cv2.resize(grid, (w, int(grid.shape[0] * w / grid.shape[1])), interpolation=cv2.INTER_AREA)
        vis = np.vstack([vis, grid])

    save_image(REVIEW_DIR / f"{meta['timepoint']}_{path.stem}_review.jpg", vis)


def main() -> None:
    meta_rows = list(csv.DictReader(META_CSV.open(encoding="utf-8")))
    meta_by_image = assign_original_ids_and_splits(meta_rows)

    cands = {
        (r["image"].strip(), r["candidate"].strip()): (int(r["x"]), int(r["y"]))
        for r in csv.DictReader(CANDS_CSV.open(encoding="utf-8"))
    }

    per_image: dict[str, list[dict]] = {img: [] for img in meta_by_image}
    seen_cands: set[tuple[str, str]] = set()
    for idx, row in enumerate(csv.DictReader(RAW_CSV.open(encoding="utf-8")), 2):
        img = row["image"].strip()
        if img not in per_image:
            raise ValueError(f"Linha {idx}: imagem desconhecida em labels_raw: {img}")
        label = row["label"].strip()
        if label not in {"germinated", "not_germinated", "inconclusive", "not_seed"}:
            raise ValueError(f"Linha {idx}: label inválido '{label}'")
        cand_id = row["candidate"].strip()
        if cand_id:
            if (img, cand_id) in seen_cands:
                raise ValueError(f"Linha {idx}: candidato duplicado {(img, cand_id)}")
            seen_cands.add((img, cand_id))
            if (img, cand_id) not in cands:
                raise ValueError(f"Linha {idx}: candidato inexistente {(img, cand_id)}")
            x, y = cands[(img, cand_id)]
        else:
            x, y = int(row["x"]), int(row["y"])

        if label == "not_seed":
            continue
        per_image[img].append({"x": x, "y": y, "status": label, "note": row["note"].strip()})

    missing_cands = set(cands) - seen_cands
    if missing_cands:
        raise ValueError(f"Candidatos sem rótulo ({len(missing_cands)}): {sorted(missing_cands)[:10]}")

    seed_rows = []
    manifest_rows = []
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for img in sorted(meta_by_image, key=lambda k: (meta_by_image[k]["timepoint"], k)):
        meta = meta_by_image[img]
        items = sorted(per_image[img], key=lambda s: (round(s["y"] / 140), s["x"]))
        counts = Counter(s["status"] for s in items)
        rel_from_dataset = (Path("..") / Path("..") / Path(meta["rel_path"])).as_posix()
        manifest_rows.append({
            "image": rel_from_dataset,
            "original_id": meta["original_id"],
            "split": meta["split"],
            "timepoint": meta["timepoint"],
            "plate_label": meta["plate_label"],
            "species": SPECIES,
            "germinated": counts["germinated"],
            "not_germinated": counts["not_germinated"],
            "inconclusive": counts["inconclusive"],
            "total": len(items),
            "label_source": LABEL_SOURCE,
        })
        for seed_idx, s in enumerate(items, 1):
            seed_rows.append({
                "image": meta["rel_path"],
                "timepoint": meta["timepoint"],
                "plate_label": meta["plate_label"],
                "original_id": meta["original_id"],
                "split": meta["split"],
                "species": SPECIES,
                "seed_id": seed_idx,
                "x": s["x"],
                "y": s["y"],
                "status": s["status"],
                "label_source": LABEL_SOURCE,
                "note": s["note"],
            })
        render_review_card(Path(meta["rel_path"]), meta, items, counts)

    SEED_OUT.parent.mkdir(parents=True, exist_ok=True)
    with SEED_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seed_rows[0]))
        w.writeheader()
        w.writerows(seed_rows)

    with MANIFEST_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        w.writeheader()
        w.writerows(manifest_rows)

    total_counts = Counter(r["status"] for r in seed_rows)
    print(
        f"Compiladas {len(seed_rows)} sementes em {len(manifest_rows)} fotos "
        f"(G={total_counts['germinated']}, N={total_counts['not_germinated']}, "
        f"?={total_counts['inconclusive']})."
    )


if __name__ == "__main__":
    main()
