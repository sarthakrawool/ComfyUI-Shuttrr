"""ComfyUI V3 nodes for Shuttrr.

- Shuttrr Image: text to image with Shuttrr's image models (Z-Image Turbo, H3-Image ...). Returns IMAGE.
- Shuttrr Video: text or image to video with Shuttrr's video models (Wan 2.2 5B, Wan 2.1 1.3B ...).
  Returns the frames as IMAGE, the clip as VIDEO, its audio and its frame rate.
- Shuttrr Generate: every request field, for any model (advanced).
- Shuttrr Unload, Shuttrr Memory: small helpers.

All of them send the request to the Shuttrr app's local engine over HTTP (default http://127.0.0.1:8484).
ComfyUI never loads MLX: Shuttrr keeps its own process and memory manager.

Importable without ComfyUI: `COMFY_AVAILABLE` is then False and only the pure helpers are usable.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from . import runner
from .client import DEFAULT_URL, ShuttrrClient, ShuttrrError

try:  # inside ComfyUI
    from comfy_api.latest import ComfyExtension, io  # type: ignore
    COMFY_AVAILABLE = True
except ImportError:  # tests, plain Python
    ComfyExtension = object  # type: ignore
    io = None  # type: ignore
    COMFY_AVAILABLE = False

UNREACHABLE = "(open the Shuttrr app, then press R to reload)"
NO_MODELS = "(no {kind} model downloaded in Shuttrr yet)"
MODES = ["default", "fast", "low_memory"]
STYLES = ["none", "3d-animated"]
PROGRESS_TOTAL = 1000
CATEGORY = "Shuttrr"


def model_options(url: Optional[str] = None, kinds=("image", "video"), timeout: float = 2.0) -> List[str]:
    """Installed model ids from GET /v1/models for a combo, filtered by kind."""
    try:
        rows = ShuttrrClient(url, timeout=timeout).models()
    except (ShuttrrError, ValueError):
        return [UNREACHABLE]
    ids = [m["id"] for m in rows
           if m.get("kind", "video") in kinds and m.get("installed", True) and m.get("family") != "dummy"]
    if not ids:  # fall back to the test model, if the user has it, so the node still runs
        ids = [m["id"] for m in rows if m.get("kind", "video") in kinds and m.get("installed", True)]
    return ids or [NO_MODELS.format(kind=" or ".join(kinds))]


def build_request(model: str, prompt: str, negative_prompt: str = "", width: int = 0, height: int = 0,
                  frames: int = 0, fps: float = 0.0, steps: int = 0, guidance: float = -1.0, seed: int = -1,
                  memory_mode: str = "default", efficiency: float = 0.0, params_json: str = "",
                  model_id: str = "", extra_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Widget values as a POST /v1/jobs body. 0 (or -1 for guidance and seed) means "model default"."""
    model = (model_id or "").strip() or model
    if not model or model.startswith("("):
        raise ValueError("No Shuttrr model selected. Open the Shuttrr app, download a model, then reload ComfyUI.")
    req: Dict[str, Any] = {"model": model, "prompt": prompt}
    if negative_prompt:
        req["negative_prompt"] = negative_prompt
    for k, v in (("width", width), ("height", height), ("frames", frames), ("steps", steps)):
        if v and int(v) > 0:
            req[k] = int(v)
    if fps and fps > 0:
        req["fps"] = float(fps)
    if guidance is not None and guidance >= 0:
        req["guidance"] = float(guidance)
    if seed is not None and int(seed) >= 0:
        req["seed"] = int(seed)
    params: Dict[str, Any] = dict(extra_params or {})
    if params_json and params_json.strip():
        try:
            extra = json.loads(params_json)
        except ValueError as e:
            raise ValueError(f"params_json is not valid JSON: {e}") from None
        if not isinstance(extra, dict):
            raise ValueError("params_json must be a JSON object")
        params.update(extra)
    if memory_mode and memory_mode != "default":
        params["mode"] = memory_mode
    if efficiency and efficiency > 0:
        params["efficiency"] = float(efficiency)
    if params:
        req["params"] = params
    return req


# ---------------------------------------------------------------- ComfyUI glue (only inside ComfyUI)

def _comfy_hooks(unique_id: Optional[str]) -> runner.Hooks:
    import comfy.model_management as mm  # type: ignore
    import comfy.utils  # type: ignore

    bar = comfy.utils.ProgressBar(PROGRESS_TOTAL, node_id=unique_id)

    def on_progress(p: float, step, steps, stage):
        bar.update_absolute(int(round(p * PROGRESS_TOTAL)), PROGRESS_TOTAL)

    def free_host_models():
        mm.unload_all_models()
        mm.soft_empty_cache()

    return runner.Hooks(on_progress=on_progress, is_interrupted=mm.processing_interrupted,
                        free_host_models=free_host_models)


def _output_dir() -> Optional[str]:
    try:
        import folder_paths  # type: ignore
        return os.path.join(folder_paths.get_temp_directory(), "shuttrr")
    except Exception:
        return None


def _lora_options() -> List[str]:
    try:
        import folder_paths  # type: ignore
        return ["none"] + list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ["none"]


def _lora_path(name: str) -> Optional[str]:
    if not name or name == "none":
        return None
    import folder_paths  # type: ignore
    path = folder_paths.get_full_path("loras", name)
    if not path:
        raise ValueError(f"LoRA not found in ComfyUI's loras folder: {name}")
    return os.path.abspath(path)


async def _run(cls, req: Dict[str, Any], *, image=None, mask=None, audio=None, free_comfy_models=True,
               keep_loaded=True, server_url=None):
    import comfy.model_management as mm  # type: ignore
    client = ShuttrrClient(server_url or DEFAULT_URL)
    try:
        res = await runner.generate(client, req, image=image, mask=mask, audio=audio,
                                    hooks=_comfy_hooks(cls.hidden.unique_id),
                                    free_host_models=free_comfy_models, keep_loaded=keep_loaded,
                                    out_dir=_output_dir())
    except runner.Interrupted:
        mm.throw_exception_if_processing_interrupted()
        raise
    if res.images is None:
        raise RuntimeError(f"Shuttrr wrote {os.path.basename(res.output_path)}, which is neither an image nor a video")
    return res


if COMFY_AVAILABLE:
    HAS_VIDEO = hasattr(io, "Video")
    HAS_AUDIO = hasattr(io, "Audio")

    def _video_from_file(path: str):
        from comfy_api.latest import InputImpl  # type: ignore
        return InputImpl.VideoFromFile(path)

    def _audio_out(res):
        from .convert import to_tensor
        a = res.audio
        return {"waveform": to_tensor(a["waveform"]), "sample_rate": a["sample_rate"]} if a else None

    def _url_input():
        return io.String.Input("server_url", default=DEFAULT_URL, optional=True, advanced=True,
                               tooltip="Address of the Shuttrr engine. The app runs it on this Mac.")

    def _seed_input():
        return io.Int.Input("seed", default=0, min=0, max=2**31 - 1, control_after_generate=True)

    class ShuttrrImage(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="ShuttrrImage", display_name="Shuttrr Image", category=CATEGORY,
                description="Make pictures with a Shuttrr image model (Z-Image Turbo, H3-Image ...). "
                            "Runs in the Shuttrr app on this Mac.",
                inputs=[
                    io.Combo.Input("model", options=model_options(DEFAULT_URL, ("image",))),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=1024, min=0, max=2048, step=16, tooltip="0 = model default"),
                    io.Int.Input("height", default=1024, min=0, max=2048, step=16, tooltip="0 = model default"),
                    io.Int.Input("steps", default=0, min=0, max=100, tooltip="0 = model default (Z-Image Turbo: 9)"),
                    _seed_input(),
                    io.Int.Input("batch_size", default=1, min=1, max=8, tooltip="pictures per request"),
                    io.Combo.Input("style", options=STYLES, default="none"),
                    io.Combo.Input("lora", options=_lora_options(), default="none",
                                   tooltip="a LoRA from ComfyUI's loras folder, applied by Shuttrr"),
                    io.Float.Input("lora_strength", default=1.0, min=0.0, max=2.0, step=0.05),
                    io.String.Input("negative_prompt", multiline=True, default="", optional=True,
                                    tooltip="used when guidance is above 1"),
                    io.Float.Input("guidance", default=-1.0, min=-1.0, max=20.0, step=0.1, optional=True, advanced=True,
                                   tooltip="-1 = model default (Z-Image Turbo runs without guidance)"),
                    io.Combo.Input("memory_mode", options=MODES, default="default", optional=True, advanced=True),
                    io.Boolean.Input("keep_loaded", default=True, optional=True, advanced=True,
                                     tooltip="off: Shuttrr frees the model after this request"),
                    _url_input(),
                ],
                outputs=[io.Image.Output(display_name="images")],
                hidden=[io.Hidden.unique_id],
            )

        @classmethod
        async def execute(cls, model, prompt, width, height, steps, seed, batch_size, style, lora, lora_strength,
                          negative_prompt="", guidance=-1.0, memory_mode="default", keep_loaded=True,
                          server_url=None) -> "io.NodeOutput":
            extra: Dict[str, Any] = {}
            if batch_size and int(batch_size) > 1:
                extra["count"] = int(batch_size)
            if style and style != "none":
                extra["style"] = style
            lp = _lora_path(lora)
            if lp:
                extra["loras"] = [{"path": lp, "strength": float(lora_strength)}]
            req = build_request(model, prompt, negative_prompt, width, height, steps=steps, guidance=guidance,
                                seed=seed, memory_mode=memory_mode, extra_params=extra)
            res = await _run(cls, req, keep_loaded=keep_loaded, server_url=server_url)
            from .convert import to_tensor
            return io.NodeOutput(to_tensor(res.images))

    class ShuttrrVideo(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            outputs = [io.Image.Output(display_name="frames")]
            if HAS_VIDEO:
                outputs.append(io.Video.Output(display_name="video"))
            if HAS_AUDIO:
                outputs.append(io.Audio.Output(display_name="audio"))
            outputs.append(io.Float.Output(display_name="fps"))
            return io.Schema(
                node_id="ShuttrrVideo", display_name="Shuttrr Video", category=CATEGORY,
                description="Make a clip with a Shuttrr video model (Wan 2.2 5B, Wan 2.1 1.3B ...). "
                            "Connect a start image for image to video. Runs in the Shuttrr app on this Mac.",
                inputs=[
                    io.Combo.Input("model", options=model_options(DEFAULT_URL, ("video",))),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=0, min=0, max=2048, step=16, tooltip="0 = Shuttrr's default for this Mac"),
                    io.Int.Input("height", default=0, min=0, max=2048, step=16, tooltip="0 = Shuttrr's default for this Mac"),
                    io.Int.Input("frames", default=0, min=0, max=1024, tooltip="0 = Shuttrr's default for this Mac"),
                    io.Int.Input("steps", default=0, min=0, max=100, tooltip="0 = Shuttrr's default for this Mac"),
                    _seed_input(),
                    io.Image.Input("start_image", optional=True, tooltip="first frame, for models that take one"),
                    io.String.Input("negative_prompt", multiline=True, default="", optional=True),
                    io.Float.Input("fps", default=0.0, min=0.0, max=60.0, step=1.0, optional=True, advanced=True,
                                   tooltip="0 = model default"),
                    io.Float.Input("guidance", default=-1.0, min=-1.0, max=20.0, step=0.1, optional=True, advanced=True,
                                   tooltip="-1 = model default"),
                    io.Combo.Input("memory_mode", options=MODES, default="default", optional=True, advanced=True,
                                   tooltip="low_memory streams the model from the SSD on small Macs"),
                    io.Boolean.Input("free_comfy_models", default=True, optional=True, advanced=True,
                                     tooltip="unload ComfyUI's own models first when Shuttrr says room is short"),
                    io.Boolean.Input("keep_loaded", default=True, optional=True, advanced=True,
                                     tooltip="off: Shuttrr frees the model after this request"),
                    _url_input(),
                ],
                outputs=outputs,
                hidden=[io.Hidden.unique_id],
            )

        @classmethod
        async def execute(cls, model, prompt, width, height, frames, steps, seed, start_image=None,
                          negative_prompt="", fps=0.0, guidance=-1.0, memory_mode="default",
                          free_comfy_models=True, keep_loaded=True, server_url=None) -> "io.NodeOutput":
            req = build_request(model, prompt, negative_prompt, width, height, frames, fps, steps, guidance,
                                seed, memory_mode)
            res = await _run(cls, req, image=start_image, free_comfy_models=free_comfy_models,
                             keep_loaded=keep_loaded, server_url=server_url)
            from .convert import to_tensor
            out = [to_tensor(res.images)]
            if HAS_VIDEO:
                out.append(_video_from_file(res.output_path) if res.kind == "video" else None)
            if HAS_AUDIO:
                out.append(_audio_out(res))
            out.append(float(res.fps or fps or 0.0))
            return io.NodeOutput(*out)

    class ShuttrrGenerate(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            inputs = [
                io.Combo.Input("model", options=model_options(DEFAULT_URL)),
                io.String.Input("prompt", multiline=True, default=""),
                io.String.Input("negative_prompt", multiline=True, default="", optional=True),
                io.Int.Input("width", default=0, min=0, max=8192, step=16, tooltip="0 = model default"),
                io.Int.Input("height", default=0, min=0, max=8192, step=16, tooltip="0 = model default"),
                io.Int.Input("frames", default=0, min=0, max=4096, tooltip="video models; 0 = model default"),
                io.Float.Input("fps", default=0.0, min=0.0, max=120.0, step=0.5, tooltip="0 = model default"),
                io.Int.Input("steps", default=0, min=0, max=1000, tooltip="0 = model default"),
                io.Float.Input("guidance", default=-1.0, min=-1.0, max=50.0, step=0.1, tooltip="-1 = model default"),
                _seed_input(),
                io.Combo.Input("memory_mode", options=MODES, default="default"),
                io.Float.Input("efficiency", default=0.0, min=0.0, max=1.0, step=0.05,
                               tooltip="low_memory slider; 0 = Shuttrr's default"),
                io.Boolean.Input("free_comfy_models", default=True,
                                 tooltip="unload ComfyUI's models first when Shuttrr says room is short"),
                io.Boolean.Input("keep_loaded", default=True,
                                 tooltip="off: Shuttrr frees its idle models after this request"),
                _url_input(),
                io.String.Input("model_id", default="", optional=True, tooltip="overrides the model combo when set"),
                io.String.Input("params_json", default="", multiline=True, optional=True,
                                tooltip="extra adapter params as a JSON object, e.g. {\"count\": 2}"),
                io.Image.Input("image", optional=True),
                io.Mask.Input("mask", optional=True),
            ]
            outputs = [io.Image.Output(display_name="images")]
            if HAS_AUDIO:
                inputs.append(io.Audio.Input("audio", optional=True))
            if HAS_VIDEO:
                outputs.append(io.Video.Output(display_name="video"))
            if HAS_AUDIO:
                outputs.append(io.Audio.Output(display_name="audio"))
            return io.Schema(node_id="ShuttrrGenerate", display_name="Shuttrr Generate (advanced)", category=CATEGORY,
                             description="Every Shuttrr request field, for any Shuttrr model.",
                             inputs=inputs, outputs=outputs, hidden=[io.Hidden.unique_id])

        @classmethod
        async def execute(cls, model, prompt, width, height, frames, fps, steps, guidance, seed, memory_mode,
                          efficiency, free_comfy_models, keep_loaded, server_url=None, negative_prompt="",
                          model_id="", params_json="", image=None, mask=None, audio=None) -> "io.NodeOutput":
            req = build_request(model, prompt, negative_prompt, width, height, frames, fps, steps, guidance,
                                seed, memory_mode, efficiency, params_json, model_id)
            res = await _run(cls, req, image=image, mask=mask, audio=audio, free_comfy_models=free_comfy_models,
                             keep_loaded=keep_loaded, server_url=server_url)
            from .convert import to_tensor
            out = [to_tensor(res.images)]
            if HAS_VIDEO:
                out.append(_video_from_file(res.output_path) if res.kind == "video" else None)
            if HAS_AUDIO:
                out.append(_audio_out(res))
            return io.NodeOutput(*out)

    class ShuttrrUnload(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="ShuttrrUnload", display_name="Shuttrr Unload", category=CATEGORY,
                             description="Free the models Shuttrr keeps in memory, so later ComfyUI nodes get the RAM.",
                             inputs=[_url_input()],
                             outputs=[io.String.Output(display_name="released")], is_output_node=True)

        @classmethod
        async def execute(cls, server_url=None) -> "io.NodeOutput":
            import asyncio
            r = await asyncio.to_thread(ShuttrrClient(server_url or DEFAULT_URL).release, None)
            return io.NodeOutput(json.dumps(r))

    class ShuttrrMemory(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="ShuttrrMemory", display_name="Shuttrr Memory", category=CATEGORY,
                             description="This Mac's memory as Shuttrr sees it (and whether a model fits), as JSON text.",
                             inputs=[io.String.Input("model", default="", optional=True), _url_input()],
                             outputs=[io.String.Output(display_name="memory")], is_output_node=True)

        @classmethod
        async def execute(cls, model="", server_url=None) -> "io.NodeOutput":
            import asyncio
            r = await asyncio.to_thread(ShuttrrClient(server_url or DEFAULT_URL).memory, model or None)
            return io.NodeOutput(json.dumps(r, indent=1))

    class ShuttrrExtension(ComfyExtension):
        async def get_node_list(self):
            return [ShuttrrImage, ShuttrrVideo, ShuttrrGenerate, ShuttrrUnload, ShuttrrMemory]

    async def comfy_entrypoint() -> ShuttrrExtension:
        return ShuttrrExtension()
