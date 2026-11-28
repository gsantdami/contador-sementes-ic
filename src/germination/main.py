"""Analisa uma foto de germinação pela linha de comando."""

import argparse
import json
from pathlib import Path

from src.germination.io import save_image
from src.germination.pipelines.germitest import GermitestPipeline
from src.germination.config import GermitestConfig
from src.germination.visualization import add_count_header, make_focus_grid


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verifica germinação em uma imagem de ensaio")
    parser.add_argument("--input", required=True, type=Path, help="Imagem JPG/JPEG/PNG")
    parser.add_argument("--seed-mode", choices=("auto", "dark", "chromatic"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    pipeline = GermitestPipeline(GermitestConfig(seed_mode=args.seed_mode))
    try:
        result = pipeline.process(args.input)
    except (FileNotFoundError, ValueError, NotImplementedError) as exc:
        parser.exit(2, f"Erro: {exc}\n")

    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.input.stem
    payload = result.to_dict()
    payload["source"] = str(args.input)
    payload["config"] = pipeline.config.to_dict()
    (args.output / f"{stem}_germination.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    marked = add_count_header(result.visualization, result.germinated,
                              result.not_germinated, result.inconclusive)
    save_image(args.output / f"{stem}_germination.png", marked)
    save_image(args.output / f"{stem}_steps.png", pipeline.steps_grid(result))
    save_image(args.output / f"{stem}_focus.png", make_focus_grid(
        result.intermediates["1. Original"], result.visualization, result.seeds
    ))
    print(result.summary())
    if result.warnings:
        print("Avisos: " + ", ".join(result.warnings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
