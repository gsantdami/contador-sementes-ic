"""Prepara recortes sem rótulos e aplica uma segunda leitura à contagem do piloto."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from experiments import pilot_model
from experiments.pilot_evaluation import (MANIFEST, OUTPUT, STATES, count_error, evaluation_partitions,
                                         load_samples, predict, read_manifest, train_groups)
from experiments.pilot_views import append_view
from experiments.pilot_vision import measure_candidates
from src.germination.io import load_bgr, resize_to_max, save_image


DECISIONS = {"G": "germinated", "N": "not_germinated", "?": "inconclusive", "X": "artifact"}


def review_candidates(original, sharpened, model):
    """Mantém a previsão original e sinaliza casos com evidência fraca em uma das leituras."""
    groups = []
    append_view(groups, original)
    append_view(groups, sharpened)
    initial = {obj["candidate"]: obj["status"] for obj in predict(model, original)}
    views = [v for g in groups for v in g["views"]]
    body, root = pilot_model.predict_scores(model, views)
    offset = 0
    result = []
    for i, group in enumerate(groups):
        right = offset + len(group["views"])
        eligible = (body[offset:right] >= .12) & (root[offset:right] >= .001)
        status = initial.get(i, "artifact")
        if eligible.any() or status != "artifact":
            result.append(dict(x=group["x"], y=group["y"], initial=status,
                               review=bool(eligible.any()) or status == "germinated"))
        offset = right
    return result


def make_tile(image, x, y, number):
    h, w = image.shape[:2]
    radius = max(1, round(77 * max(h, w) / 1280))
    canvas = np.full((2*radius, 2*radius, 3), 40, np.uint8)
    left, right = max(0, x-radius), min(w, x+radius)
    top, bottom = max(0, y-radius), min(h, y+radius)
    canvas[top-y+radius:bottom-y+radius, left-x+radius:right-x+radius] = image[top:bottom, left:right]
    crop = cv2.resize(canvas, (180, 180), interpolation=cv2.INTER_CUBIC)
    tile = cv2.copyMakeBorder(crop, 0, 20, 0, 0, cv2.BORDER_CONSTANT, value=(246, 246, 246))
    cv2.putText(tile, str(number), (5, 195), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (25, 25, 25), 1, cv2.LINE_AA)
    return tile


def write_packet(records, paths, directory):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Escolha uma pasta de revisão vazia para preservar as leituras existentes.")
    queue = [(key, item) for key, items in records.items() for item in items if item["review"]]
    # Misturar fotos e horários mantém as decisões independentes da sequência do ensaio.
    def order(pair):
        name, item = pair
        return hashlib.sha256(f"{name}|{item['x']:.2f}|{item['y']:.2f}".encode()).digest()
    queue.sort(key=order)
    tiles = []
    for number, (key, item) in enumerate(queue, 1):
        item["id"] = number
        image = load_bgr(paths[key])
        tiles.append(make_tile(image, round(item["x"]), round(item["y"]), number))
        if len(tiles) == 25 or number == len(queue):
            while len(tiles) < 25:
                tiles.append(np.full_like(tiles[0], 246))
            sheet = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, 25, 5)])
            save_image(directory / f"folha_{(number-1)//25+1:02}.jpg", sheet)
            tiles.clear()
    (directory/"itens.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf8")
    with (directory/"decisoes.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "decisao"])
        writer.writerows((n, "") for n in range(1, len(queue)+1))
    print(f"{len(records)} fotos e {len(queue)} recortes para revisão.")


def apply_decisions(directory):
    records = json.loads((directory/"itens.json").read_text(encoding="utf8"))
    needed = {item["id"] for items in records.values() for item in items if item["review"]}
    decisions = {}
    with (directory/"decisoes.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            number = int(row["id"])
            value = row["decisao"].strip().upper()
            if number in decisions or number not in needed or value not in DECISIONS:
                raise ValueError(f"Revisão inválida ou incompleta no recorte {number}. Use G, N, ? ou X.")
            decisions[number] = DECISIONS[value]
    if needed != decisions.keys():
        raise ValueError("Faltam decisões de revisão.")
    counts = []
    for image, items in records.items():
        final = Counter(decisions[item["id"]] if item["review"] else item["initial"] for item in items)
        counts.append(dict(image=image, automatic=sum(item["initial"]=="germinated" for item in items),
                           **{status: final[status] for status in STATES}, total=sum(final[s] for s in STATES),
                           reviewed=sum(item["review"] for item in items)))
    with (directory/"contagens.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    return counts


def review_image(image, scale, original, model):
    sharp = cv2.addWeighted(image, 1.8, cv2.GaussianBlur(image, (0, 0), 2.2), -.8, 0)
    items = review_candidates(original, measure_candidates(sharp), model)
    for item in items:
        item["x"] /= scale
        item["y"] /= scale
    return items


def prepare_pilot(directory, folder):
    samples = load_samples(folder)
    records, paths = {}, {}
    for training, validation in evaluation_partitions(samples):
        model = train_groups(samples, training)
        for key in validation:
            sample = samples[key]
            name = "/".join(key)
            paths[name] = folder.joinpath(*key) if folder else Path(sample["manifest"]["image"])
            image, scale = resize_to_max(load_bgr(paths[name]), 1280)
            records[name] = review_image(image, scale, sample["candidates"], model)
    write_packet(records, paths, directory)


def evaluate_review(directory):
    counts = {r["image"]: r for r in apply_decisions(directory)}
    rows = []
    for reference in read_manifest(MANIFEST):
        name = reference["timepoint"] + "/" + Path(reference["image"]).name
        if name not in counts:
            raise ValueError(f"Foto do manifesto ausente na revisão: {name}")
        row = counts.pop(name)
        expected = reference["germinated"]
        error, percent, passed = count_error(expected, row["germinated"])
        rows.append(dict(image=name, split=reference["split"], reference=expected,
                         **{key: row[key] for key in ("automatic", "germinated", "reviewed")},
                         absolute_error=error, error_percent=percent, within_10_percent=passed))
    if counts:
        raise ValueError("A revisão contém fotos fora do manifesto do piloto.")
    with (directory/"resultado_piloto.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("preparar")
    prepare.add_argument("input", type=Path, help="Uma foto ou pasta de fotos")
    prepare.add_argument("directory", type=Path, help="Pasta vazia para as folhas e decisões")
    prepare.add_argument("--calibration", type=Path, default=OUTPUT/"calibracao.json")
    apply = sub.add_parser("aplicar")
    apply.add_argument("directory", type=Path)
    pilot = sub.add_parser("preparar-piloto", help="83 fotos únicas com a mesma validação por ensaio")
    pilot.add_argument("directory", type=Path)
    pilot.add_argument("--folder", type=Path)
    score = sub.add_parser("avaliar-piloto", help="Comparar decisões já preenchidas com o manifesto")
    score.add_argument("directory", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.command == "preparar-piloto":
        prepare_pilot(args.directory, args.folder)
        return
    if args.command == "avaliar-piloto":
        rows = evaluate_review(args.directory)
        print(f"{sum(r['within_10_percent'] for r in rows)}/{len(rows)} fotos na margem.")
        return
    if args.command == "aplicar":
        apply_decisions(args.directory)
        return
    source = args.input
    paths = ({source.name: source} if source.is_file() else
             {p.relative_to(source).as_posix(): p for p in sorted(source.rglob("*"))
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}})
    if not paths:
        parser.error("Nenhuma foto encontrada.")
    model = json.loads(args.calibration.read_text(encoding="utf8"))
    if model.get("version", 1) != 1:
        parser.error("A revisão usa a calibração automática de uma imagem (primeira versão).")
    records = {}
    for key, path in paths.items():
        image, scale = resize_to_max(load_bgr(path), 1280)
        records[key] = review_image(image, scale, measure_candidates(image), model)
    write_packet(records, paths, args.directory)


if __name__ == "__main__":
    main()
