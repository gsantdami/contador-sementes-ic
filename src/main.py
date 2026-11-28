"""Executa o contador de sementes pela linha de comando."""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.image.loader import load_image, save_image
from src.region import add_region_options, select_region, validate_region
from src.image.synthetic import generate_synthetic_seed_image
from src.pipeline import SeedCounterPipeline, PipelineConfig, PipelineResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Seed Counter - Digital Image Processing for Seed Detection and Counting",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to an input image or folder containing images.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="results",
        help="Output directory to save processed visualizations and logs.",
    )
    parser.add_argument(
        "--method", "-m",
        type=str,
        default="otsu",
        choices=["otsu", "adaptive", "fixed"],
        help="Segmentation thresholding method.",
    )
    parser.add_argument(
        "--watershed", "-w",
        action="store_true",
        help="Enable Distance Transform + Watershed to separate touching/clustered seeds.",
    )
    parser.add_argument(
        "--watershed-ratio",
        type=float,
        default=0.35,
        help="Peak ratio for sure foreground marker extraction in watershed.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=15.0,
        help="Minimum area in pixels to filter out noise specks.",
    )
    parser.add_argument(
        "--max-area",
        type=float,
        default=None,
        help="Maximum area in pixels (optional upper bound).",
    )
    parser.add_argument(
        "--max-dimension", "--max-dim",
        type=int,
        default=None,
        help="Optional maximum image dimension for downscaling high-resolution images.",
    )
    parser.add_argument(
        "--no-normalize-light",
        action="store_true",
        help="Disable automatic illumination background normalization.",
    )
    parser.add_argument(
        "--norm-method",
        type=str,
        default="background",
        choices=["background", "clahe", "tophat", "none"],
        help="Illumination normalization technique to flatten paper background shadows.",
    )
    parser.add_argument(
        "--adaptive-block-size",
        type=int,
        default=51,
        help="Neighborhood block size for adaptive thresholding (must be odd integer > 1).",
    )
    parser.add_argument(
        "--adaptive-c",
        type=float,
        default=12.0,
        help="Constant subtracted from local mean in adaptive thresholding.",
    )
    parser.add_argument(
        "--blur-ksize",
        type=int,
        default=5,
        help="Gaussian blur kernel size for preprocessing.",
    )
    parser.add_argument(
        "--no-morphology",
        action="store_true",
        help="Disable morphological opening/closing operations.",
    )
    parser.add_argument(
        "--no-clear-border",
        action="store_true",
        help="Disable automatic removal of artifacts touching image borders.",
    )
    parser.add_argument(
        "--save-steps",
        action="store_true",
        default=True,
        help="Save multi-panel diagnostic summary grid of intermediate pipeline stages.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate synthetic demonstration image with known ground truth in dataset/raw/.",
    )
    parser.add_argument(
        "--seed-count",
        type=int,
        default=25,
        help="Number of seeds to generate when using --generate-sample.",
    )

    add_region_options(parser)
    return parser.parse_args()


def process_single_image(
    image_path: Path,
    pipeline: SeedCounterPipeline,
    output_dir: Path,
    save_steps: bool = True,
    roi=None,
    interactive: bool = False,
) -> PipelineResult | None:
    """Conta as sementes de uma foto e salva os resultados."""
    print(f"\n[+] Processing: {image_path.name}")
    source = image_path
    if interactive or roi is not None:
        image = load_image(image_path)
        if interactive:
            roi = select_region(image)
            if roi is None:
                print(f"Seleção cancelada: {image_path.name}")
                return None
        validate_region(image, roi)
        x, y, width, height = roi
        source = image[y:y + height, x:x + width]
    result = pipeline.process(source)
    print(result.summary())

    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = image_path.stem

    annotated_path = output_dir / f"{base_name}_detected.png"
    save_image(annotated_path, result.visualization)
    print(f"    -> Saved detection: {annotated_path}")

    if save_steps and result.summary_grid is not None:
        grid_path = output_dir / f"{base_name}_steps_grid.png"
        save_image(grid_path, result.summary_grid)
        print(f"    -> Saved pipeline stages: {grid_path}")

    mask_path = output_dir / f"{base_name}_mask.png"
    save_image(mask_path, result.mask)

    meta_path = output_dir / f"{base_name}_metrics.json"
    serializable_seeds = [
        {
            "id": s["id"],
            "area": round(float(s["area"]), 2),
            "centroid": [round(float(s["centroid"][0]), 2), round(float(s["centroid"][1]), 2)],
            "bbox": [int(x) for x in s["bbox"]],
            "circularity": round(float(s.get("circularity", 0.0)), 3),
        }
        for s in result.seeds
    ]
    meta_data = {
        "filename": image_path.name,
        "seed_count": result.count,
        "rejected_count": len(result.rejected),
        "statistics": result.counting_result.statistics,
        "seeds": serializable_seeds,
    }
    if roi is not None:
        meta_data["roi"] = list(roi)
        meta_data["working_size"] = list(result.mask.shape[:2][::-1])
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2, ensure_ascii=False)
    print(f"    -> Saved metrics JSON: {meta_path}")

    return result


def main() -> None:
    args = parse_args()

    sample_path = Path("dataset/raw/sample_seeds.png")
    if args.input is None:
        if args.generate_sample or not sample_path.exists():
            print("\n[*] Generating synthetic demonstration image with ground truth...")
            img, gt_count, gt_meta = generate_synthetic_seed_image(
                width=800,
                height=600,
                seed_count=args.seed_count,
                include_touching=True,
                include_noise_specks=True,
                seed=42,
            )
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            save_image(sample_path, img)

            gt_path = Path("dataset/ground_truth/sample_seeds_gt.json")
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(gt_path, "w", encoding="utf-8") as f:
                json.dump({"ground_truth_count": gt_count, "metadata": gt_meta}, f, indent=2)

            print(f"    -> Saved synthetic sample: {sample_path} (Ground Truth Count: {gt_count})")
            print(f"    -> Saved ground truth info: {gt_path}")

        args.input = str(sample_path)
    elif args.generate_sample:
        print("\n[*] Generating synthetic demonstration image with ground truth...")
        img, gt_count, gt_meta = generate_synthetic_seed_image(
            width=800,
            height=600,
            seed_count=args.seed_count,
            include_touching=True,
            include_noise_specks=True,
            seed=42,
        )
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(sample_path, img)
        gt_path = Path("dataset/ground_truth/sample_seeds_gt.json")
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump({"ground_truth_count": gt_count, "metadata": gt_meta}, f, indent=2)
        print(f"    -> Saved synthetic sample: {sample_path} (Ground Truth Count: {gt_count})")

    config = PipelineConfig(
        apply_blur=True,
        blur_ksize=args.blur_ksize,
        normalize_light=not args.no_normalize_light,
        norm_method=args.norm_method,
        max_dimension=args.max_dimension,
        segmentation_method=args.method,
        adaptive_block_size=args.adaptive_block_size,
        adaptive_c=args.adaptive_c,
        use_morphology=not args.no_morphology,
        clear_borders=not args.no_clear_border,
        use_watershed=args.watershed,
        watershed_ratio=args.watershed_ratio,
        min_area=args.min_area,
        max_area=args.max_area,
    )
    pipeline = SeedCounterPipeline(config=config)
    output_dir = Path(args.output)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[!] Error: Specified input path does not exist: {input_path}", file=sys.stderr)
        sys.exit(1)

    target_files: List[Path] = []
    if input_path.is_file():
        target_files.append(input_path)
    elif input_path.is_dir():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"):
            target_files.extend(input_path.glob(ext))
            target_files.extend(input_path.glob(ext.upper()))
        target_files = sorted(list(set(target_files)))

    if not target_files:
        print(f"[!] No valid image files found in: {input_path}")
        sys.exit(1)

    print(f"\n[*] Processing {len(target_files)} image(s) with Seed Counter Pipeline...")
    total_detected = 0
    for file_path in target_files:
        res = process_single_image(
            file_path,
            pipeline=pipeline,
            output_dir=output_dir,
            save_steps=args.save_steps,
            roi=args.roi,
            interactive=args.select_roi,
        )
        if res is not None:
            total_detected += res.count

    print(f"\n[OK] Processing finished. Total seeds detected across all images: {total_detected}")
    print(f"     Results saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
