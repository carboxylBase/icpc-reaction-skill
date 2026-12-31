"""Optional offline seam proposals. No changes to the default or frozen plans."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .planning import windows

_OVERLAP = 5
_MIN_STEP = 36  # At least 41 decoded frames including the five-frame history.
_MAX_STEP = 76  # At most 81 decoded frames.


def motion_windows(
    n: int,
    motion: Sequence[float] | np.ndarray,
    *,
    protected: Iterable[tuple[int, int]] = (),
    extra_window: bool = False,
) -> list[tuple[int, int, int]]:
    """Propose (start, length, overlap) windows for a continuous 151–901 frame take.

    motion[i] measures frame i -> i+1, e.g. RGB mean absolute difference over
    the union of the target masks. Supply n-1 real pairs, never tail padding.
    For a first retained frame c, keep the five history frames and the first
    three new frames [c-5, c+3) clear of known entry, occlusion or contact
    intervals [start, end). Infeasible constraints raise ValueError.

    Keep the default window count unless explicitly budgeting one more.
    Minimize total seam motion. Ties prefer the existing cuts (even spacing
    with an extra window), then the earlier sequence. Rebuild references
    and prompts from the proposal before using it for a new experiment.
    """
    if type(n) is not int or not 151 <= n <= 901:
        raise ValueError("Expected a long take of 151–901 frames")
    if type(extra_window) is not bool:
        raise ValueError("extra_window must be boolean")
    values = np.asarray(motion, dtype=np.float64)
    if values.shape != (n - 1,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected n-1 finite nonnegative motion scores")
    blocked = np.zeros(n, dtype=bool)
    for start, end in protected:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= n:
            raise ValueError("Expected protected intervals [start, end) within the take")
        blocked[start:end] = True

    baseline = windows(n, long_video=True)
    padded = baseline[-1][0] + baseline[-1][1]
    count = len(baseline) + int(extra_window)
    targets = [s + overlap for s, _, overlap in baseline[1:]]
    if extra_window:
        targets = [round(padded * i / count) for i in range(1, count)]

    # Retain the best (cost, displacement, cuts) for each reachable end.
    # A virtual end at 5 gives the first window the same stride as later ones.
    paths = {_OVERLAP: (0.0, 0, ())}
    for index, target in enumerate(targets, 1):
        remaining = count - index
        lo = max(_OVERLAP + index * _MIN_STEP, padded - remaining * _MAX_STEP)
        hi = min(_OVERLAP + index * _MAX_STEP, padded - remaining * _MIN_STEP)
        next_paths = {}
        for cut in range(lo, hi + 1, 4):
            if blocked[cut - _OVERLAP : cut + 3].any():
                continue
            # Weight the cut pair and the mean of all seven local pairs equally.
            # A single duplicated frame should not hide a fast gesture.
            local = values[cut - _OVERLAP : cut + 2]
            cost = (values[cut - 1] + local.mean()) / 2
            best = min(
                (path for end, path in paths.items() if _MIN_STEP <= cut - end <= _MAX_STEP),
                default=None,
            )
            if best is not None:
                total, offset, cuts = best
                next_paths[cut] = (total + cost, offset + abs(cut - target), cuts + (cut,))
        if not next_paths:
            raise ValueError(f"No feasible {count}-window plan avoids the protected frames")
        paths = next_paths

    _, _, cuts = min(paths.values())
    result = []
    start = 0
    for end in (*cuts, padded):
        result.append((start, end - start, _OVERLAP if start else 0))
        start = end - _OVERLAP
    return result
