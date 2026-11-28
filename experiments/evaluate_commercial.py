"""Compara as contagens de germinação com as anotações das plantas comerciais."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2

from experiments.pilot_evaluation import CONTRAST_OUTPUT, count_error, infer_region
from src.germination.io import load_bgr
from src.germination.pipelines.germitest import GermitestPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("plantasComerciais-teste-germinacao/plantas comerciais"))
    reports = Path("results/plantas_comerciais_amostra")
    parser.add_argument("--reference", type=Path, default=reports / "por_foto.csv")
    parser.add_argument("--calibration", type=Path, default=CONTRAST_OUTPUT / "calibracao.json")
    parser.add_argument("--output", type=Path, default=reports / "comparacao_germitest.csv")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    pipeline = GermitestPipeline()
    models = json.loads(args.calibration.read_text(encoding="utf8")) if args.calibration.exists() else {"version": 1}
    with args.reference.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))

    by_split = defaultdict(list)
    for row in rows:
        path = args.folder / row["imagem"]
        ref = int(row["germinadas_referencia"])
        germ_g = pipeline.process(path).germinated
        _, objs, _ = infer_region(load_bgr(path), None, models)
        unif_g = sum(o["status"] == "germinated" for o in objs)
        err_g, _, ok_g = count_error(ref, germ_g)
        err_u, _, ok_u = count_error(ref, unif_g)
        row["novo"] = germ_g
        row["erro_absoluto"] = err_g
        row["novo_na_margem"] = ok_g
        row["piloto_unificado"] = unif_g
        row["erro_piloto_unificado"] = err_u
        row["piloto_unificado_na_margem"] = ok_u
        by_split[row["conjunto"]].append((ref, germ_g, err_g, ok_g, unif_g, err_u, ok_u))
        by_split["all"].append((ref, germ_g, err_g, ok_g, unif_g, err_u, ok_u))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for split, items in by_split.items():
        tot_ref = sum(x[0] for x in items)
        tot_err_g = sum(x[2] for x in items)
        tot_err_u = sum(x[5] for x in items)
        summary[split] = dict(
            images=len(items),
            expected=tot_ref,
            germitest_predicted=sum(x[1] for x in items),
            germitest_abs_error=tot_err_g,
            germitest_wape_percent=round(100 * tot_err_g / tot_ref, 2) if tot_ref else 0.0,
            germitest_within_10_percent=sum(int(x[3]) for x in items),
            unified_predicted=sum(x[4] for x in items),
            unified_abs_error=tot_err_u,
            unified_wape_percent=round(100 * tot_err_u / tot_ref, 2) if tot_ref else 0.0,
            unified_within_10_percent=sum(int(x[6]) for x in items),
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
