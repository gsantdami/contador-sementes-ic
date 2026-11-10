"""Avaliação de contagens por imagem de germitest, separadas por conjunto.

O CSV de entrada deve ter: image, original_id, split, germinated,
not_germinated. ``original_id`` identifica o ensaio fotografado e impede que
imagens do mesmo ensaio apareçam em conjuntos diferentes. Métricas por
semente (precisão/recovação/F1) exigem anotações de instância e não podem ser
inferidas apenas destas contagens.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from src.germination.pipelines.germitest import GermitestPipeline

REQUIRED_COLUMNS = {"image", "original_id", "split", "germinated", "not_germinated"}
SPLITS = {"development", "validation", "test"}


def read_manifest(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError(f"CSV deve conter: {', '.join(sorted(REQUIRED_COLUMNS))}")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV sem imagens")
    original_splits = {}
    for index, row in enumerate(rows, 2):
        if not row["original_id"] or not row["image"]:
            raise ValueError(f"Linha {index}: image e original_id são obrigatórios")
        if row["split"] not in SPLITS:
            raise ValueError(f"Linha {index}: split inválido")
        previous = original_splits.setdefault(row["original_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"Ensaio {row['original_id']} aparece em splits diferentes")
        for key in ("germinated", "not_germinated"):
            try:
                row[key] = int(row[key])
            except ValueError as exc:
                raise ValueError(f"Linha {index}: {key} deve ser inteiro") from exc
            if row[key] < 0:
                raise ValueError(f"Linha {index}: {key} deve ser não negativo")
        row["image"] = str((path.parent / row["image"]).resolve())
    return rows


def evaluate(rows, pipelines=None):
    if pipelines is None:
        pipelines = {"germitest": GermitestPipeline()}
    details = []
    groups = defaultdict(list)
    for row in rows:
        result = pipelines["germitest"].process(row["image"])
        item = {
            "image": row["image"], "original_id": row["original_id"],
            "split": row["split"],
            "ground_truth": {"germinated": row["germinated"],
                             "not_germinated": row["not_germinated"]},
            "prediction": result.summary_dict(),
            "absolute_error_germinated": abs(result.germinated - row["germinated"]),
            "absolute_error_not_germinated": abs(result.not_germinated - row["not_germinated"]),
        }
        details.append(item)
        groups[row["split"]].append(item)
    summary = [
        {"split": split, "images": len(items),
         "mae_germinated": sum(x["absolute_error_germinated"] for x in items) / len(items),
         "mae_not_germinated": sum(x["absolute_error_not_germinated"] for x in items) / len(items)}
        for split, items in sorted(groups.items())
    ]
    return {"summary": summary, "images": details}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Avalia contagens de germinação em germitest")
    parser.add_argument("manifest", type=Path, help="CSV com ground truth manual")
    parser.add_argument("--output", type=Path, default=Path("results/germination_evaluation.json"))
    args = parser.parse_args(argv)
    try:
        report = evaluate(read_manifest(args.manifest))
    except (FileNotFoundError, ValueError, NotImplementedError) as exc:
        parser.exit(2, f"Erro: {exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
