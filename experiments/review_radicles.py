"""Reproduzir a auditoria de pontos visuais e os histogramas de desenvolvimento."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

from src.germination.io import load_bgr

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def compare(labels, directory):
    rows = []
    for filename in sorted({r["image"] for r in labels}):
        path = directory / (Path(filename).stem + "_germination.json")
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        available = list(data["seeds"])
        for point in (p for p in labels if p["image"] == filename):
            xy = np.array([float(point["x"]), float(point["y"])]) * data["scale"]
            matches = [(np.linalg.norm(xy - s["centroid"]), i) for i, s in enumerate(available)]
            dist, i = min(matches, default=(np.inf, -1))
            pred = available.pop(i)["status"] if dist <= 12 * data["scale"] else "missed"
            rows.append({**point, "prediction": pred})
    return rows


def histogram(photo, output):
    # Pequenas amostras visuais na foto do pepino. Coordenadas na imagem original.
    samples = {"Papel": [(620, 238), (760, 368), (682, 552)],
               "Semente": [(614, 214), (734, 363), (717, 550)],
               "Radícula": [(618, 197), (719, 531), (693, 515)]}
    bgr = load_bgr(photo)
    lab = cv2.cvtColor(bgr.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    channels = (lab[..., 0], lab[..., 2], hsv[..., 1])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, channel, name in zip(axes, channels, ("L*", "b*", "S (HSV, 8 bits)")):
        groups = [np.concatenate([channel[y-1:y+2, x-1:x+2].ravel() for x,y in points])
                  for points in samples.values()]
        bins = np.histogram_bin_edges(np.concatenate(groups), bins=10)
        for label, values in zip(samples, groups):
            ax.hist(values, bins=bins, histtype="step", linewidth=2, label=label)
        ax.set_xlabel(name)
    axes[0].set_ylabel("Pixels")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    with Path("dataset/germination/visual_review.csv").open(encoding="utf8") as file:
        labels = list(csv.DictReader(file))
    rows = compare(labels, args.results)
    if not rows:
        parser.error("A pasta precisa conter os JSON das fotos avaliadas")
    with (args.results / "revisao.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key, n in sorted(Counter((r["split"], r["visual_status"], r["prediction"]) for r in rows).items()):
        print(*key, n)
    sample = args.results / "photo_4900017743382383722_y_germination.json"
    if sample.exists():
        histogram(json.loads(sample.read_text(encoding="utf8"))["source"], args.results / "histogramas_pepino.png")


if __name__ == "__main__":
    main()
