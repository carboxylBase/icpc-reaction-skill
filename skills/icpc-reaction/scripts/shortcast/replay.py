"""Build an isolated window for experiments, without changing normal generation."""

from pathlib import PurePosixPath

from .graph import _relative, build_graph


def replay_graph(manifest, index, prefix, output_prefix, *, history, drive):
    """Use pre-cut inputs and a history video, all beginning at the selected window.

    Pre-cut both the drive and the matching ID video (shoulder_id.mkv for a
    shoulder trial, ids.mkv otherwise) to length frames. Supply exactly overlap
    decoded frames for history. Replaying compressed frames is approximate.
    """
    build_graph(manifest, prefix, output_prefix)  # Validate the full schedule first.
    windows = manifest["windows"]
    if type(index) is not int or not 0 < index < len(windows):
        raise ValueError("Expected a non-initial window index")
    part = windows[index]
    overlap, length = part["overlap"], part["length"]
    if not overlap or not manifest.get("carry_history", True):
        raise ValueError("Selected window must have a history")
    keep = min(length, manifest["frames"] - part["start"]) - overlap
    if keep <= 0:
        raise ValueError("No new frames in this window")
    spec = dict(
        manifest,
        windows=[dict(part, start=0, overlap=0)],
        frames=length,
        seed=manifest["seed"] + index,
    )
    graph = build_graph(spec, prefix, output_prefix)

    def only(kind):
        (inputs,) = (n["inputs"] for n in graph.values() if n["class_type"] == kind)
        return inputs

    def add(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    base = PurePosixPath(prefix)
    cond = only("WanSCAILToVideo")
    trim = only("ImageFromBatch")
    scale = graph[cond["pose_video"][0]]["inputs"]
    source = graph[scale["image"][0]]["inputs"]["video"]
    graph[source[0]]["inputs"]["file"] = str(base / _relative(drive))
    video = add("LoadVideo", file=str(base / _relative(history)))
    cond.update(
        previous_frames=add("GetVideoComponents", video=video),
        previous_frame_count=overlap,
        # The node subtracts overlap internally. A pre-cut drive starts at zero.
        video_frame_offset=overlap,
    )
    trim.update(batch_index=overlap, length=keep)
    return graph
