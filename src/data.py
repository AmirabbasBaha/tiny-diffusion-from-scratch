"""
Data loading/preprocessing.

Two sources are supported:
  1. load_digit_data() — scikit-learn's built-in 8x8 digits dataset
     (1797 images, ships with sklearn, no download required).
  2. load_images_from_folder() — your own images from a folder, resized
     down and converted to grayscale.

Both normalize pixel values to [-1, 1], the standard range diffusion
models are trained on.
"""

import glob
import os

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits


def load_digit_data():
    """
    Returns:
        x: (N, 64) float64 array, pixel values normalized to [-1, 1].
        image_shape: (8, 8) — original image shape, for un-flattening.
    """
    digits = load_digits()
    images = digits.images.astype(np.float64)  # (N, 8, 8), values in [0, 16]
    x = images.reshape(images.shape[0], -1)     # (N, 64)
    x = (x / 16.0) * 2.0 - 1.0                  # [0, 16] -> [-1, 1]
    return x, images.shape[1:]


def load_images_from_folder(folder_path: str, image_size=(16, 16)):
    """
    Loads every image in a folder, converts to grayscale, resizes to
    `image_size`, flattens, and normalizes to [-1, 1] — same format
    load_digit_data() returns, so train.py/sample.py work unchanged.

    Args:
        folder_path: path to a folder of images (.jpg, .jpeg, .png, .bmp).
        image_size: (height, width) to resize every image to. Keep this
            small (16x16 to 32x32) — this is a plain MLP with no
            convolutional structure, so it doesn't scale well to large,
            detailed images. Bigger than ~32x32 will train slowly and
            produce mostly-blurry results.

    Returns:
        x: (N, H*W) float64 array, normalized to [-1, 1].
        image_shape: (H, W)
    """
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff")
    paths = []
    for ext in extensions:
        paths.extend(glob.glob(os.path.join(folder_path, ext)))
        paths.extend(glob.glob(os.path.join(folder_path, ext.upper())))
    paths = sorted(set(paths))

    if not paths:
        raise FileNotFoundError(
            f"No images found in {folder_path} (looked for .jpg/.jpeg/.png/.bmp/.tiff)"
        )

    images = []
    for path in paths:
        img = Image.open(path).convert("L")           # grayscale
        img = img.resize((image_size[1], image_size[0]), Image.LANCZOS)
        images.append(np.asarray(img, dtype=np.float64))

    images = np.stack(images, axis=0)                  # (N, H, W), values in [0, 255]
    x = images.reshape(images.shape[0], -1)
    x = (x / 255.0) * 2.0 - 1.0                         # [0, 255] -> [-1, 1]

    print(f"Loaded {len(paths)} images from {folder_path}, resized to {image_size}")
    return x, image_size


def unnormalize(x: np.ndarray, max_pixel_value: float = 16.0) -> np.ndarray:
    """
    Inverse of the [-1, 1] normalization.

    Args:
        max_pixel_value: 16.0 for the digits dataset, 255.0 for images
            loaded via load_images_from_folder.
    """
    x = np.clip(x, -1.0, 1.0)
    return (x + 1.0) / 2.0 * max_pixel_value
