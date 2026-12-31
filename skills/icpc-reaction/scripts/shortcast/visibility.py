"""Offline visibility proposals for known IDs in one continuous shot."""

from collections.abc import Mapping

import numpy as np

from .planning import intervals


def _series(values, name):
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError(f"{name} must be a non-empty series of finite nonnegative values")
    return data


def _measurements(track):
    if isinstance(track, Mapping):
        if "sizes" not in track:
            raise ValueError("track requires sizes")
        area = _series(track["sizes"], "sizes")
        scores = _series(track["scores"], "scores") if "scores" in track else None
        if scores is not None and len(scores) != len(area):
            raise ValueError("scores and sizes must have the same length")
        return area, scores
    data = np.asarray(track)
    if data.ndim == 3:
        if data.dtype != bool or not data.size:
            raise ValueError("use a non-empty boolean mask [frames, height, width] per ID")
        data = np.count_nonzero(data, axis=(1, 2))
    return _series(data, "sizes"), None


def _anchor(area, scores, confirmed, start, end):
    candidates = np.flatnonzero(confirmed[start:end]) + start
    if scores is not None and scores[candidates].max() > 0:
        quality, basis = scores[candidates], "score"
    else:
        # A single bloated mask is poor evidence of a good reference frame.
        padded = np.pad(area[start:end], 1)
        local = candidates - start
        quality = np.minimum(area[candidates], np.maximum(padded[local], padded[local + 2]))
        basis = "area"
    best = candidates[quality == quality.max()]
    return int(best[np.argmin(abs(2 * best - (start + end - 1)))]), basis


def _appearances(area, scores, enter, hold, min_frames, max_gap):
    if len(area) < min_frames:
        return []
    # A short false detection, however large, cannot set the shot-wide scale.
    floors = np.lib.stride_tricks.sliding_window_view(area, min_frames).min(axis=1)
    sustained = floors[floors > 0]
    if not sustained.size:
        return []
    scale = np.percentile(sustained, 75)
    confirmed = np.zeros(len(area), dtype=bool)
    for start, end in intervals(area >= enter * scale):
        if end - start >= min_frames:
            confirmed[start:end] = True

    spans = []
    for start, end in intervals(area >= hold * scale):
        core = np.flatnonzero(confirmed[start:end])
        if not core.size:
            continue
        # Recover a faint leading edge, but don't backdate through a long
        # low-level trace that would never have triggered an entry on its own.
        start += max(0, int(core[0]) - (min_frames - 1))
        if spans and start - spans[-1]["end"] <= max_gap:
            previous = spans[-1]
            previous["gaps"].append([previous["end"], start])
            previous["end"] = end
        else:
            spans.append(dict(start=start, end=end, gaps=[]))

    for span in spans:
        span["anchor"], span["anchor_basis"] = _anchor(
            area, scores, confirmed, span["start"], span["end"]
        )
    return spans


def plan_visibility(tracks, *, enter=0.10, hold=0.03, min_frames=3, max_gap=2):
    """Propose per-ID appearances and chronological boundary events, without inference.

    Pass {actor_id: track} for the entire unpadded shot. Each track is either
    planning.analyse's result (sizes and optional scores), a frame-area vector,
    or that actor's boolean mask [T,H,W]. IDs must already be consistent.
    For raw areas/masks, remove background specks first. Area-only anchors
    cannot assess image detail, cropping or identity.

    Entry requires min_frames consecutive strong samples. enter and hold are
    fractions of the actor's 75th percentile sustained area. Once confirmed,
    keep weaker observations down to hold. Join two confirmed runs separated by
    at most max_gap frames. Retain gaps as uncertain, never as anchor choices.
    Defaults target 15 fps. Frame ranges are zero-based and half-open.

    A track starting at frame zero is "present". A track ending at the shot
    boundary has no observed exit. Simultaneous exits sort before arrivals.
    """
    if not isinstance(tracks, Mapping) or not tracks:
        raise ValueError("expected a non-empty mapping from ID to track")
    if not 0 < hold <= enter <= 1:
        raise ValueError("expected 0 < hold <= enter <= 1")
    if type(min_frames) is not int or min_frames < 1 or type(max_gap) is not int or max_gap < 0:
        raise ValueError("min_frames must be a positive integer and max_gap a nonnegative integer")

    appearances, events = {}, []
    frames = None
    for actor, track in tracks.items():
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("expected non-empty string IDs")
        area, scores = _measurements(track)
        if frames is not None and len(area) != frames:
            raise ValueError("all tracks must have the same length")
        frames = len(area)
        spans = _appearances(area, scores, enter, hold, min_frames, max_gap)
        appearances[actor] = spans
        for index, span in enumerate(spans):
            start, end = span["start"], span["end"]
            kind = "present" if start == 0 else ("reenter" if index else "enter")
            events.append(dict(frame=start, actor=actor, type=kind))
            if end < frames:
                events.append(dict(frame=end, actor=actor, type="exit"))
    events.sort(key=lambda event: (event["frame"], event["type"] != "exit", event["actor"]))
    return dict(frames=frames, appearances=appearances, events=events)
