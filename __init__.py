"""ComfyUI-Shuttrr: run Shuttrr's local MLX image and video models from ComfyUI.

ComfyUI loads `comfy_entrypoint` (V3 schema) and serves `WEB_DIRECTORY` (the Shuttrr node colours).
Outside ComfyUI this file defines nothing; use the `shuttrr_comfy` package directly.
"""

WEB_DIRECTORY = "./web"

try:
    from .shuttrr_comfy.nodes import COMFY_AVAILABLE
except ImportError:  # loaded as a plain directory (not a package): nothing to register
    COMFY_AVAILABLE = False

if COMFY_AVAILABLE:
    from .shuttrr_comfy.nodes import comfy_entrypoint  # noqa: F401

__all__ = ["comfy_entrypoint", "WEB_DIRECTORY"] if COMFY_AVAILABLE else ["WEB_DIRECTORY"]
