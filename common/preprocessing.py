"""Image filters evaluated in the preprocessing experiment (instructions, part 1).

This module is the ONLY implementation of the filters. It is used:
  - by common/prepare_dataset.py to build data/processed/filtered/
  - by common/make_filter_examples.py for the before/after figures
  - by each detection/<model>/detector.py at inference time (videos, tracking),
    so new images are filtered exactly like the training images.

Only pixel-value filters live here. Model-specific input handling (resize,
letterbox, normalisation, annotation format) belongs in detection/<model>/data/.

    import cv2
    from common.preprocessing import apply_filter
    img = cv2.imread("bee_001.jpg")                   # BGR uint8
    out = apply_filter(img, "clahe")                  # default parameters
    out = apply_filter(img, "clahe", clip_limit=3.0)  # override a parameter

The hive videos are infrared, i.e. grayscale stored in 3 identical channels.
Filters work on the gray image and return the same shape as the input
(H x W or H x W x 3), dtype uint8.
"""
import cv2
import numpy as np

# Filter used for the "filtered" dataset variant. Change it here (only here),
# then rebuild the dataset with `python -m common.prepare_dataset`.
SELECTED_FILTER = "clahe"

DEFAULT_PARAMS = {
    # Local contrast enhancement: evens out the bright frame / dark corners
    # and makes the bees' outline stand out from the comb.
    "clahe": {"clip_limit": 2.0, "tile_grid": 8},
    # Sharpening: restores the outline of bees blurred by motion.
    "unsharp": {"sigma": 2.0, "amount": 1.0},
    # Edge-preserving denoising.
    "bilateral": {"diameter": 7, "sigma_color": 50.0, "sigma_space": 50.0},
    # Global brightness curve (< 1 brightens, > 1 darkens).
    "gamma": {"gamma": 0.8},
    # CLAHE followed by sharpening.
    "clahe_unsharp": {"clip_limit": 2.0, "tile_grid": 8, "sigma": 2.0, "amount": 1.0},
}


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Expected an H x W or H x W x 3 image, got shape {image.shape}")


def clahe(gray: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(gray)


def unsharp(gray: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)


def bilateral(gray: np.ndarray, diameter: int, sigma_color: float, sigma_space: float) -> np.ndarray:
    return cv2.bilateralFilter(gray, diameter, sigma_color, sigma_space)


def gamma(gray: np.ndarray, gamma: float) -> np.ndarray:
    table = ((np.arange(256) / 255.0) ** gamma * 255).round().astype(np.uint8)
    return cv2.LUT(gray, table)


def clahe_unsharp(gray: np.ndarray, clip_limit: float, tile_grid: int, sigma: float, amount: float) -> np.ndarray:
    return unsharp(clahe(gray, clip_limit, tile_grid), sigma, amount)


FILTERS = {
    "clahe": clahe,
    "unsharp": unsharp,
    "bilateral": bilateral,
    "gamma": gamma,
    "clahe_unsharp": clahe_unsharp,
}


def get_params(name: str, **overrides) -> dict:
    """Default parameters of a filter, updated with `overrides`."""
    if name not in FILTERS:
        raise ValueError(f"Unknown filter '{name}'. Available: {', '.join(FILTERS)}")
    unknown = set(overrides) - set(DEFAULT_PARAMS[name])
    if unknown:
        raise ValueError(f"Unknown parameter(s) for '{name}': {', '.join(sorted(unknown))}")
    return {**DEFAULT_PARAMS[name], **overrides}


def apply_filter(image: np.ndarray, name: str | None, **params) -> np.ndarray:
    """Apply filter `name` to a uint8 image. `name=None` or "none" returns the image unchanged
    (the "original" variant), so callers can always go through this function."""
    if name in (None, "none"):
        return image
    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}")
    out = FILTERS[name](to_gray(image), **get_params(name, **params))
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if image.ndim == 3 else out
