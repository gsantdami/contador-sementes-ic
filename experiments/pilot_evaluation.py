"""Avalia o ensaio piloto por foto. Consulte --help para usar outra pasta ou uma ROI."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from experiments import pilot_model, pilot_contrast
from experiments.pilot_vision import measure_candidates
from experiments.pilot_views import measure_views
from src.germination.config import GermitestConfig
from src.germination.evaluation import read_manifest
from src.germination.io import load_bgr, resize_to_max, save_image
from src.germination.pipelines.germitest import GermitestPipeline


DATA = Path("dataset/germination")
LABELS = DATA / "ensaio_piloto_seed_labels.csv"
MANIFEST = DATA / "ensaio_piloto_manifest_counts.csv"
OUTPUT = Path("results/ensaio_piloto_avaliacao")
PHOTO_OUTPUT = Path("results/ensaio_piloto_avaliacao_v2")
CONTRAST_OUTPUT = Path("results/ensaio_piloto_contraste")
STATES = ("germinated", "not_germinated", "inconclusive")
ROOT_THRESHOLD = .50


def count_error(expected, predicted):
    difference = abs(predicted - expected)
    percent = 100 * difference / expected if expected else None
    return difference, percent, 10 * difference <= expected


def match(candidates, labels, scale):
    """Pareamento um a um, pelo par mais próximo, até 16 px na escala de trabalho."""
    distances = sorted(
        (np.hypot(c["x"] - int(r["x"])*scale, c["y"] - int(r["y"])*scale), i, j)
        for i, c in enumerate(candidates) for j, r in enumerate(labels)
    )
    matches, assigned = {}, set()
    for distance, i, j in distances:
        if distance >= 16:
            break
        if i not in matches and j not in assigned:
            matches[i] = labels[j]
            assigned.add(j)
    return matches


def train_groups(samples, keys, *, photometric=False, contrast=False):
    use_views = photometric or contrast
    rows = []
    for key in keys:
        for i, candidate in enumerate(samples[key]["candidates"]):
            label = samples[key]["matches"].get(i, {})
            rows.extend(dict(view, ref=label.get("status","artifact"), note=label.get("note",""))
                        for view in (candidate["views"] if use_views else [candidate]))
    model = pilot_model.fit(rows, photometric=use_views)
    if contrast:
        model.update(version=3, germinated_threshold=.37,
                     clean_radicle_mid=5.5, clean_radicle_solo=9.5, clean_min_view=.08)
    return model


def predict(models, candidates):
    if not candidates:
        return []
    version = models.get("version", 1)
    if version in (2, 3):
        lengths = [len(c["views"]) for c in candidates]
        offsets = np.cumsum([0, *lengths[:-1]])
        flat = [view for c in candidates for view in c["views"]]
        body_flat, root_flat = pilot_model.predict_scores(models, flat)
        body = np.add.reduceat(body_flat, offsets) / lengths
        root = np.add.reduceat(root_flat, offsets) / lengths
        max_view = np.maximum.reduceat(root_flat, offsets)
    else:
        body, root = pilot_model.predict_scores(models, candidates)
        max_view = root
    objects = []
    threshold = models.get("germinated_threshold", ROOT_THRESHOLD)
    rc_mid = models.get("clean_radicle_mid", 5.5)
    rc_solo = models.get("clean_radicle_solo", 9.5)
    min_view = models.get("clean_min_view", .08)
    for i, (candidate, seed_score, root_score, peak_score) in enumerate(zip(candidates, body, root, max_view)):
        if seed_score < .45:
            continue
        clean_rc = float(candidate.get("clean_radicle", 0.))
        effective = float(root_score)
        if version == 3 and ((clean_rc >= rc_mid and peak_score >= min_view) or clean_rc >= rc_solo):
            effective = max(effective, threshold + min(.4, .03 * clean_rc))
        if candidate["edge"] <= 1:
            status = "inconclusive"
        elif effective >= threshold:
            status = "germinated"
        elif effective >= .10 or clean_rc >= 2.5:
            status = "inconclusive"
        else:
            status = "not_germinated"
        objects.append(dict(
            candidate=i, x=candidate["x"], y=candidate["y"], status=status,
            root_score=round(effective, 4),
            clean_radicle=round(clean_rc, 3),
            radicle_points=candidate.get("radicle_points", []),
        ))
    return objects


def evaluate_image(sample, models, disagreements):
    objects = predict(models, sample["candidates"])
    counts = Counter(obj["status"] for obj in objects)
    row = sample["manifest"]
    image_key = f"{row['timepoint']}/{Path(row['image']).name}"
    detected = {obj["candidate"]: obj for obj in objects}
    matched_labels = set()
    for i, label in sample["matches"].items():
        matched_labels.add(label["seed_id"])
        status = detected.get(i, {}).get("status","undetected")
        if (label["status"] == "germinated") != (status == "germinated"):
            disagreements.append(dict(image=image_key,split=row["split"],x=label["x"],y=label["y"],
                                      reference=label["status"],prediction=status))
    for label in sample["labels"]:
        if label["seed_id"] not in matched_labels and label["status"] == "germinated":
            disagreements.append(dict(image=image_key,split=row["split"],x=label["x"],y=label["y"],
                                      reference="germinated",prediction="undetected"))
    for obj in objects:
        if obj["candidate"] not in sample["matches"] and obj["status"]=="germinated":
            disagreements.append(dict(image=image_key,split=row["split"],x=round(obj["x"]/sample["scale"]),
                                      y=round(obj["y"]/sample["scale"]),reference="unmatched",prediction="germinated"))
    exp = row["germinated"]
    diff, percent, passed = count_error(exp, counts["germinated"])
    true_pos = sum(obj["status"] == "germinated" and
                   sample["matches"].get(obj["candidate"], {}).get("status") == "germinated"
                   for obj in objects)
    return dict(image=image_key,
                original_id=row["original_id"], split=row["split"], timepoint=row["timepoint"],
                expected=exp, predicted=counts["germinated"], absolute_error=diff,
                error_percent=percent, within_10_percent=passed,
                expected_total=int(row["total"]), predicted_total=len(objects),
                not_germinated=counts["not_germinated"], inconclusive=counts["inconclusive"],
                matched_germinated=true_pos, baseline_germinated=sample["baseline"])


def summarize(rows):
    total = sum(r["expected"] for r in rows)
    errors = sum(r["absolute_error"] for r in rows)
    baseline = [count_error(r["expected"],r["baseline_germinated"]) for r in rows]
    matched = sum(r["matched_germinated"] for r in rows)
    predicted = sum(r["predicted"] for r in rows)
    finite = [r["error_percent"] for r in rows if r["error_percent"] is not None]
    return dict(images=len(rows), expected=total, predicted=predicted,
                within_10_percent=sum(r["within_10_percent"] for r in rows),
                zero_reference_false_alarms=sum(r["expected"]==0 and r["predicted"]>0 for r in rows),
                max_error_percent_nonzero=max(finite,default=None),
                sum_absolute_error=errors, mae=errors/len(rows),
                wape_percent=100*errors/total if total else None,
                precision=matched/predicted if predicted else None,
                recall=matched/total if total else None,
                f1=2*matched/(total+predicted) if total+predicted else None,
                baseline_within_10_percent=sum(item[2] for item in baseline),
                baseline_sum_absolute_error=sum(item[0] for item in baseline))


def load_samples(folder, *, photometric=False, contrast=False):
    annotations = defaultdict(list)
    with LABELS.open(encoding="utf-8-sig",newline="") as file:
        for row in csv.DictReader(file):
            annotations[(row["timepoint"],Path(row["image"]).name)].append(row)
    samples = {}
    baseline = GermitestPipeline()
    for row in read_manifest(MANIFEST):
        key = (row["timepoint"],Path(row["image"]).name)
        if key in samples:
            raise ValueError(f"Foto repetida no manifesto: {key}")
        path = folder.joinpath(*key) if folder else Path(row["image"])
        original = load_bgr(path)
        image, scale = resize_to_max(original,1280)
        if contrast:
            candidates = measure_views(image, clean_radicle=True, include_clahe=True)
        elif photometric:
            candidates = measure_views(image)
        else:
            candidates = measure_candidates(image)
        labels = annotations[key]
        counts = Counter(r["status"] for r in labels)
        if any(counts[s] != int(row[s]) for s in STATES) or len(labels) != int(row["total"]):
            raise ValueError(f"Rótulos por semente e contagens incompatíveis: {key}")
        samples[key] = dict(manifest=row,candidates=candidates,matches=match(candidates,labels,scale),
                            labels=labels, scale=scale,
                            baseline=baseline.process(path).germinated)
    return samples


def evaluation_partitions(samples):
    """Cada foto de desenvolvimento é avaliada fora de seu grupo de treino."""
    development = [key for key,sample in samples.items() if sample["manifest"]["split"]=="development"]
    groups = sorted({samples[k]["manifest"]["original_id"] for k in development})
    random.Random(417).shuffle(groups)
    for index in range(5):
        held = set(groups[index::5])
        training = [k for k in development if samples[k]["manifest"]["original_id"] not in held]
        validation = [k for k in development if samples[k]["manifest"]["original_id"] in held]
        yield training, validation
    yield development, [k for k, s in samples.items() if s["manifest"]["split"] != "development"]


def evaluate(folder, output, *, photometric=False, contrast=False):
    samples = load_samples(folder, photometric=photometric, contrast=contrast)
    rows = []
    disagreements = []
    for training, validation in evaluation_partitions(samples):
        models = train_groups(samples, training, photometric=photometric, contrast=contrast)
        rows.extend(evaluate_image(samples[k], models, disagreements) for k in validation)
    rows.sort(key=lambda r:r["image"])
    output.mkdir(parents=True,exist_ok=True)
    with (output/"por_foto.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output/"divergencias_por_semente.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["image","split","x","y","reference","prediction"])
        writer.writeheader()
        writer.writerows(sorted(disagreements,key=lambda r:r["image"]))
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"]].append(row)
        groups[row["split"]+"/"+row["timepoint"]].append(row)
    summary = {key:summarize(items) for key,items in groups.items()}
    for name,value in (("resumo",summary),("calibracao",models)):
        (output/f"{name}.json").write_text(json.dumps(value,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2))


def inside_roi(x, y, roi):
    return roi is None or (roi[0] <= x < roi[0]+roi[2] and roi[1] <= y < roi[1]+roi[3])


def select_region(original):
    """Converte os cantos arrastados no preview para a resolução da fotografia."""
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


def _detect_pilot_on_region(crop_bgr, roi_in_crop, models):
    from experiments.labeling.make_pilot_sheets import detect_paper_roi_discs
    work_max = min(1280, max(crop_bgr.shape[:2]))
    image, scale = resize_to_max(crop_bgr, work_max)
    roi_mask = None
    if roi_in_crop is not None:
        rx, ry, rw, rh = (int(round(v * scale)) for v in roi_in_crop)
        h_s, w_s = image.shape[:2]
        rect_mask = np.zeros((h_s, w_s), np.uint8)
        rect_mask[max(0, ry):min(h_s, ry + max(1, rh)), max(0, rx):min(w_s, rx + max(1, rw))] = 255
        disc_mask, _ = detect_paper_roi_discs(image)
        overlap = cv2.bitwise_and(rect_mask, disc_mask)
        # Se a ROI contém o disco de papel da placa de Petri, exclui os cantos escuros da bancada/borda!
        roi_mask = overlap if np.count_nonzero(overlap) >= 0.15 * max(1, np.count_nonzero(rect_mask)) else rect_mask
    version = models.get("version", 1)
    if version == 3:
        candidates = measure_views(image, roi_mask=roi_mask, clean_radicle=True, include_clahe=True)
    elif version == 2:
        candidates = measure_views(image, roi_mask=roi_mask)
    else:
        candidates = measure_candidates(image, roi_mask=roi_mask)
    predicted = predict(models, candidates)
    return predicted, candidates, scale


def infer_region(original, roi, models):
    """Executa detecção na imagem (ou recorte da ROI selecionada) unificando
    o ensaio piloto (aquênios escuros alongados) e plantas comerciais em germitest.
    """
    h, w = original.shape[:2]
    if roi is not None:
        rx, ry, rw, rh = roi
        if min(rx, ry) < 0 or min(rw, rh) <= 0 or rx + rw > w or ry + rh > h:
            raise ValueError(f"ROI fora da imagem de {w} × {h} pixels.")
        margin = 48
        cx0, cy0 = max(0, rx - margin), max(0, ry - margin)
        cx1, cy1 = min(w, rx + rw + margin), min(h, ry + rh + margin)
        crop_bgr = original[cy0:cy1, cx0:cx1]
        roi_in_crop = [rx - cx0, ry - cy0, rw, rh]
    else:
        cx0, cy0 = 0, 0
        crop_bgr = original
        roi_in_crop = None

    pilot_objs, pilot_cands, p_scale = _detect_pilot_on_region(crop_bgr, roi_in_crop, models)

    # Morfologia característica dos aquênios alongados em bastão do ensaio piloto
    accepted_ids = {obj["candidate"] for obj in pilot_objs}
    accepted_views = [
        (pilot_cands[i]["views"][0] if "views" in pilot_cands[i] else pilot_cands[i])
        for i in accepted_ids
    ]
    med_aspect = float(np.median([v["aspect"] for v in accepted_views])) if accepted_views else 0.0
    med_len = float(np.median([v["length"] for v in accepted_views])) if accepted_views else 0.0
    is_achene_rod = (
        bool(accepted_views)
        and med_len >= 24.0
        and med_aspect >= 4.0
    )

    work_max = min(1280, max(crop_bgr.shape[:2]))
    germ_res = GermitestPipeline(GermitestConfig(working_max_dimension=work_max)).process(crop_bgr, roi_rect=roi_in_crop)
    has_commercial_seedlings = bool(germ_res.seeds) and all(
        s.reason in ("developed_seedling", "near_roi_border_or_excluded_object", "clipped_by_image_border")
        for s in germ_res.seeds
    )

    if is_achene_rod and not has_commercial_seedlings:
        mode = "piloto"
        objects = []
        radicle_px = []
        for obj in pilot_objs:
            ox = cx0 + obj["x"] / p_scale
            oy = cy0 + obj["y"] / p_scale
            if inside_roi(ox, oy, roi):
                pts = [
                    (int(round(cx0 + px / p_scale)), int(round(cy0 + py / p_scale)))
                    for px, py in obj.get("radicle_points", [])
                ]
                radicle_px.extend(pts)
                objects.append(dict(
                    x=round(float(ox), 1), y=round(float(oy), 1),
                    status=obj["status"], root_score=obj["root_score"],
                ))
        return mode, objects, radicle_px

    mode = "comercial_germitest"
    g_scale = germ_res.scale
    objects = []
    for s in germ_res.seeds:
        ox = cx0 + s.centroid[0] / g_scale
        oy = cy0 + s.centroid[1] / g_scale
        if inside_roi(ox, oy, roi):
            objects.append(dict(
                x=round(float(ox), 1), y=round(float(oy), 1),
                status=s.status.value, root_score=round(float(s.protrusion_ratio), 4),
            ))
    rad_mask = germ_res.intermediates.get("Radiculas separadas")
    radicle_px = []
    if rad_mask is not None and rad_mask.any():
        ry_m, rx_m = np.nonzero(rad_mask > 0)
        for px, py in zip(rx_m, ry_m):
            ox, oy = int(round(cx0 + px / g_scale)), int(round(cy0 + py / g_scale))
            if inside_roi(ox, oy, roi):
                radicle_px.append((ox, oy))
    return mode, objects, radicle_px


def run_image(path, roi, calibration, output, interactive=False):
    original = load_bgr(path)
    if interactive:
        roi = select_region(original)
        if roi is None:
            print("Seleção cancelada.")
            return
    models = json.loads(calibration.read_text(encoding="utf8"))
    mode, objects, radicle_px = infer_region(original, roi, models)
    colors = dict(zip(STATES, ((0, 200, 0), (0, 0, 220), (0, 180, 255))))
    canvas = original.copy()
    h, w = canvas.shape[:2]
    for rx, ry in radicle_px:
        if 0 <= rx < w and 0 <= ry < h:
            canvas[ry, rx] = (255, 255, 0)
    for obj in objects:
        cv2.circle(canvas, (round(obj["x"]), round(obj["y"])), 14, colors[obj["status"]], 2)
    counts = Counter(obj["status"] for obj in objects)
    result = dict(
        image=str(path), roi=roi, mode=mode, total=len(objects),
        **{state: counts[state] for state in STATES}, objects=objects,
    )
    if roi:
        x, y, width, height = roi
        cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), (255, 120, 0), 2)
    output.mkdir(parents=True, exist_ok=True)
    save_image(output / f"{path.stem}_piloto.jpg", canvas)
    (output / f"{path.stem}_piloto.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps({k: v for k, v in result.items() if k != "objects"}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--folder",type=Path,help="Pasta do piloto com as subpastas 48H e 72H do manifesto")
    group.add_argument("--input",type=Path,help="Uma foto para inferência com os parâmetros congelados")
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--roi",type=int,nargs=4,metavar=("X","Y","LARGURA","ALTURA"),
                        help="Considera os centros dentro do retângulo, em pixels da foto original")
    region.add_argument("--select-roi",action="store_true",help="Arrastar com o mouse a região da foto")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--photometric", action="store_true", help="Reproduzir a comparação experimental de três versões da foto")
    method.add_argument("--legacy", action="store_true", help="Reproduzir o modelo inicial do piloto")
    parser.add_argument("--calibration",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if (args.roi or args.select_roi) and not args.input:
        parser.error("Selecionar uma região requer --input; a avaliação usa a foto inteira")
    cv2.setNumThreads(2)
    default_dir = PHOTO_OUTPUT if args.photometric else OUTPUT if args.legacy else CONTRAST_OUTPUT
    output = args.output or default_dir
    if args.input:
        run_image(args.input,args.roi,args.calibration or default_dir/"calibracao.json",output,args.select_roi)
    else:
        evaluate(args.folder, output, photometric=args.photometric, contrast=not (args.legacy or args.photometric))


if __name__ == "__main__":
    main()
