"""Opt-in experiment for one edge entry. Propose a control region, never an RGB edit."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .edge_review import edge_profile, review_edge
from .media import SLOTS


def propose_support(labels, *, slot, side="left", max_extra=0.065, lookahead=12, fade=3):
    """Return an independent ID sequence and the future evidence used for each proposal.

    For a single late arrival in a fixed close shot with the head near the top.
    Restrict the caller's input to that event. A head-only entrance can be real,
    so this alternative must be inspected before rendering. No changes to other
    labeled actors. Unmarked background people are not protected by an ID map.
    """
    if (
        labels.dtype != np.uint8
        or labels.ndim != 4
        or labels.shape[-1] != 3
        or not 1 <= len(labels) <= 81
        or slot not in SLOTS
        or side not in ("left", "right")
    ):
        raise ValueError("expected one short BGR ID clip, a valid slot and an edge")
    if not 0 < max_extra <= 0.1 or type(lookahead) is not int or lookahead < 3:
        raise ValueError("invalid expansion or lookahead")
    if type(fade) is not int or fade < 1:
        raise ValueError("fade must be a positive integer")
    color = SLOTS[slot]
    src = labels if side == "left" else labels[:, :, ::-1]
    out = src.copy()
    h, w = src.shape[1:3]
    profiles = [edge_profile(cv.inRange(f, color, color) > 0) for f in src]
    evidence = []
    runs = review_edge(profiles)
    if len(runs) == 1:
        start, end = runs[0]
        # Require three consecutive later views with a broader visible shoulder.
        # Never borrow from an actor who left the crop and came back.
        for j in range(end, min(len(src), end + lookahead)):
            if profiles[j]["head"] < 0.07:
                break
            if j < end + 2:
                continue
            refs = profiles[j - 2 : j + 1]
            ratios = [ref["ratio"] for ref in refs]
            if min(ratios) >= 0.5:
                target = float(np.clip(np.median(ratios), 0.5, 0.8))
                evidence.append(dict(span=[start, end], anchors=[j - 2, j - 1, j], ratio=target))
                break
    if evidence:
        y = np.arange(h) / h
        # One smooth shoulder lobe fades towards the chin and lower torso.
        shape = np.interp(y, [0.20, 0.30, 0.39, 0.55, 0.75], [0, 0.44, 1, 1, 0])
        shape = shape**2 * (3 - 2 * shape)
        x = np.arange(w)
        for i in range(start, min(j + 1, end + fade)):
            fraction = min(1.0, (i - start + 1) / fade, (end + fade - i) / fade)
            extra = np.clip(target * profiles[i]["head"] - profiles[i]["shoulder"], 0, max_extra)
            if not extra:
                continue
            actor = cv.inRange(src[i], color, color) > 0
            blank = (src[i] == 255).all(axis=2)
            allowed = np.logical_and.accumulate(blank | actor, axis=1)
            extent = np.where(actor, x + 1, 0).max(axis=1)
            limit = (profiles[i]["shoulder"] + extra * fraction) * w * shape
            bound = np.minimum(limit, extent + w * max_extra)
            out[i][blank & allowed & (x < bound[:, None])] = color
    return (out if side == "left" else out[:, :, ::-1].copy()), evidence
