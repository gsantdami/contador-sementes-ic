"""Module responsible for loading and saving images safely.
"""

from pathlib import Path
from typing import Union
import cv2
import numpy as np


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Loads an image from the given path in BGR format.

    Uses numpy fromfile + cv2.imdecode to ensure compatibility with
    Unicode / accent characters in Windows filesystem paths.

    Args:
        image_path: Path to the image file (JPG, PNG, etc.).

    Returns:
        np.ndarray: Loaded image in BGR format (shape HxWxC, uint8).

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    # Read binary bytes first to support non-ASCII characters in paths on Windows
    try:
        raw_data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)
    except Exception as e:
        raise ValueError(f"Failed to read image file {image_path}: {e}") from e

    if image is None:
        raise ValueError(
            f"Failed to decode image from path: {image_path}. "
            "File may be corrupted or in an unsupported format."
        )

    return image


def save_image(output_path: Union[str, Path], image: np.ndarray) -> bool:
    """Saves an image to disk, ensuring directory existence and Unicode safety.

    Args:
        output_path: Target path to save the image.
        image: Image array to save (HxW or HxWxC, uint8).

    Returns:
        bool: True if saving succeeded.

    Raises:
        ValueError: If the image cannot be encoded.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ext = path.suffix if path.suffix else ".png"
    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError(f"Could not encode image with extension {ext}")

    with open(path, "wb") as f:
        f.write(encoded.tobytes())

    return True
