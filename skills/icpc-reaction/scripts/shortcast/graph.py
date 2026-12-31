"""Build a SCAIL-2 replacement graph for the ComfyUI 0.48 API, offline."""

from pathlib import PurePosixPath

DEFAULT_MODELS = {
    "unet": "wan2.1_14B_SCAIL_2_int8_convrot.safetensors",
    "dpo": "wan2.1_SCAIL_2_DPO_lora_bf16.safetensors",
    "lightx2v": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "vae": "Wan2_1_VAE_bf16.safetensors",
    "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "clip_vision": "clip_vision_h.safetensors",
}


def _relative(name):
    if (
        not isinstance(name, str)
        or not name.strip()
        or "\\" in name
        or ":" in name
        or any(part in ("", ".", "..") for part in name.split("/"))
    ):
        raise ValueError(f"Expected a relative POSIX path, got {name!r}")
    return name


def _integer(obj, key, minimum, maximum):
    value = obj.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


def control_files(manifest):
    """Keep assessment tied to the original video when inference uses a cue."""
    if "shoulder_trial" in manifest:
        trial = manifest["shoulder_trial"]
        if not isinstance(trial, dict) or trial.get("mode") != "grow":
            raise ValueError("Unknown shoulder trial")
        return "shoulder.mkv", "shoulder_id.mkv"
    return "drive.mp4", "ids.mkv"


def build_graph(manifest: dict, prefix: str, output_prefix: str) -> dict:
    """Return the API graph itself. The caller wraps it in a prompt request.

    Paths are relative to ComfyUI/input and ComfyUI/output respectively.
    Input videos must include the last window's padding. Each reference image
    must be paired with its RGB identity map, primary reference first.
    Set long_video to true for more than two windows, up to 901 output frames.
    """
    directory = PurePosixPath(_relative(prefix) if prefix else ".")
    _relative(output_prefix)
    overrides = manifest.get("models", {})
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULT_MODELS.keys():
        raise ValueError(f"models must use keys from {list(DEFAULT_MODELS)}")
    models = {**DEFAULT_MODELS, **{k: _relative(v) for k, v in overrides.items()}}
    long_video = manifest.get("long_video") is True
    history = manifest.get("carry_history", True)
    if type(history) is not bool or (not history and not long_video):
        raise ValueError("Disabling carry_history is for controlled long_video trials only")
    windows = manifest.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("Expected a nonempty list of windows")
    if not long_video and len(windows) > 2:
        raise ValueError("Expected one or two windows")
    width = _integer(manifest, "width", 32, 16384)
    height = _integer(manifest, "height", 32, 16384)
    if width % 32 or height % 32:
        raise ValueError("width and height must be multiples of 32")
    frames = _integer(manifest, "frames", 1, 901 if long_video else 162)
    seed = _integer(manifest, "seed", 0, (1 << 64) - len(windows))
    steps = _integer(manifest, "steps", 1, 10000)
    fps = manifest.get("fps")
    if type(fps) not in (int, float) or not 1 <= fps <= 120:
        raise ValueError("fps must be in [1, 120]")

    graph = {}

    def add(kind, **inputs):
        key = str(len(graph) + 1)
        graph[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    def load(name, *, video=False, mask=False):
        path = str(directory / _relative(name))
        if video:
            image = add("GetVideoComponents", video=add("LoadVideo", file=path))
        else:
            image = add("LoadImage", image=path)
        return add(
            "ImageScale",
            image=image,
            width=width,
            height=height,
            upscale_method="nearest-exact" if mask else "area",
            crop="disabled",
        )

    def join(first, second):
        if first is None:
            return second
        return add("ImageBatch", image1=first, image2=second)

    def batch(images, start, count):
        return add("ImageFromBatch", image=images, batch_index=start, length=count)

    base = add("UNETLoader", unet_name=models["unet"], weight_dtype="default")
    dpo = add("LoraLoaderModelOnly", model=base, lora_name=models["dpo"], strength_model=1.0)
    fast = add("LoraLoaderModelOnly", model=dpo, lora_name=models["lightx2v"], strength_model=0.8)
    model = add("ModelSamplingSD3", model=fast, shift=5.0)
    # The original turbo graph computes sigmas before the shift.
    sigmas = add("BasicScheduler", model=fast, scheduler="simple", steps=steps, denoise=1.0)
    sampler = add("KSamplerSelect", sampler_name="euler")
    vae = add("VAELoader", vae_name=models["vae"])
    clip = add("CLIPLoader", clip_name=models["clip"], type="wan", device="default")
    vision = add("CLIPVisionLoader", clip_name=models["clip_vision"])
    negative = add("CLIPTextEncode", text="", clip=clip)
    video_path, id_path = control_files(manifest)
    drive = load(video_path, video=True)
    ids = load(id_path, video=True, mask=True)

    movie = previous = None
    end = previous_length = 0
    for index, window in enumerate(windows):
        start = _integer(window, "start", 0, end)
        length = _integer(window, "length", 1, 81)
        overlap = _integer(window, "overlap", 0, min(previous_length, length - 1))
        if length % 4 != 1 or (overlap and overlap % 4 != 1):
            raise ValueError("length and nonzero overlap must be 4k+1")
        if start + overlap != end:
            raise ValueError("Window start and overlap must meet the previous end")
        count = min(start + length, frames) - end
        if count <= 0:
            raise ValueError("Each window must contribute at least one output frame")
        refs = window.get("refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Each window requires at least one reference")
        if not isinstance(window.get("prompt"), str):
            raise ValueError("Each window requires a text prompt")
        images = masks = None
        for ref in refs:
            image = load(ref.get("image"))
            if images is None:
                primary = load(ref["vision_image"]) if "vision_image" in ref else image
            images = join(images, image)
            masks = join(masks, load(ref.get("mask"), mask=True))

        # The anchor indexes one decoded window. WanSCAILToVideo subtracts its
        # length from the cumulative video_frame_offset to align the drive.
        anchor = {}
        if overlap and history:
            anchor["previous_frames"] = batch(previous, previous_length - overlap, overlap)
        cond = add(
            "WanSCAILToVideo",
            positive=add("CLIPTextEncode", text=window["prompt"], clip=clip),
            negative=negative,
            vae=vae,
            width=width,
            height=height,
            length=length,
            batch_size=1,
            replacement_mode=True,
            pose_video=drive,
            pose_video_mask=ids,
            pose_strength=1.0,
            pose_start=0.0,
            pose_end=1.0,
            reference_image=images,
            reference_image_mask=masks,
            clip_vision_output=add(
                "CLIPVisionEncode", clip_vision=vision, image=primary, crop="none"
            ),
            # The node subtracts the anchor length only if an anchor is supplied.
            # Keep the drive frames and the trimmed output interval identical.
            video_frame_offset=end if history else start,
            previous_frame_count=overlap or 5,
            **anchor,
        )
        sample = add(
            "SamplerCustom",
            model=model,
            add_noise=True,
            noise_seed=seed + index,
            cfg=1.0,
            positive=cond,
            negative=[cond[0], 1],
            sampler=sampler,
            sigmas=sigmas,
            latent_image=[cond[0], 2],
        )
        previous = add("VAEDecode", samples=[sample[0], 1], vae=vae)
        movie = join(movie, batch(previous, overlap, count))
        previous_length = length
        end = start + length

    if end < frames:
        raise ValueError("Windows do not cover all requested frames")
    video = add("CreateVideo", images=movie, fps=float(fps))
    add(
        "SaveVideo",
        video=video,
        filename_prefix=output_prefix,
        format="mp4",
        **{"format.codec": "h264", "format.codec.encoding": "auto"},
    )
    return graph
