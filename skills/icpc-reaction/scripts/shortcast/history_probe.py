"""Conservative masks for testing suspected highlights in decoded video history."""

import cv2 as cv
import numpy as np


def gold_history_mask(frame, plate, allowed, *, min_pixels=12):
    """Select bright chromatic residuals inside an independently approved region.

    All inputs are aligned. The plate must show unobstructed static background.
    Returns a soft 8-bit mask, zero outside the ROI and over dark occluders.
    This is a diagnostic for gold-colored protrusions, not a person segmenter.
    """
    if (
        frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[-1] != 3
        or plate.dtype != np.uint8
        or plate.shape != frame.shape
        or allowed.shape != frame.shape[:2]
        or allowed.dtype != np.bool_
        or min_pixels < 1
    ):
        raise ValueError("Expected two BGR8 frames and a matching boolean region")

    def chroma(image):
        b, g, r = cv.split(image.astype(np.int16))
        return np.minimum(g, r) - b

    gold = chroma(frame)
    # A dark finger may have a similar hue. Prevent expansion onto its shadow.
    bright = frame[:, :, 1] >= 135
    support = allowed & bright & (chroma(plate) < 42)
    seed = support & (gold >= 50) & (gold - chroma(plate) >= 34)
    count, labels, stats, _ = cv.connectedComponentsWithStats(seed.astype(np.uint8))
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv.CC_STAT_AREA] >= min_pixels
    core = keep[labels].astype(np.uint8) * 255
    expanded = cv.dilate(core, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    alpha = cv.GaussianBlur(expanded, (5, 5), 0.9)
    alpha[~support] = 0
    return alpha
