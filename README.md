<p align="center"><img src="assets/icon.png" width="96" alt="Shuttrr"></p>

# ComfyUI-Shuttrr

Run [Shuttrr](https://shuttrr.sarthakrawool.com)'s local image and video models from ComfyUI on a Mac.

Shuttrr is a free, open-source Mac app that runs big MLX models (Z-Image Turbo, H3-Image, Wan 2.2 5B,
Wan 2.1 1.3B) on Macs with as little as 16 GB, by loading or streaming each part only when it is needed. These
nodes send the job to the Shuttrr app on your Mac and hand the result back to ComfyUI as normal `IMAGE`, `VIDEO`
and `AUDIO` outputs, so you can wire Shuttrr into any graph: upscalers, face fixes, video combine, and so on.

ComfyUI never loads the model itself. Shuttrr keeps its own process and memory manager, so the two don't fight
over your RAM.

![Shuttrr Image and Shuttrr Video nodes in ComfyUI](assets/workflow.png)

## Install

1. Install [Shuttrr](https://github.com/sarthakrawool/shuttrr/releases/latest), open it, and download a model
   (Models > Download a Model).
2. Install this pack:
   - **ComfyUI Manager:** search for *Shuttrr*.
   - **By hand:**
     ```bash
     cd ComfyUI/custom_nodes
     git clone https://github.com/sarthakrawool/ComfyUI-Shuttrr
     ```
3. Restart ComfyUI. The nodes are under **Shuttrr** in the node menu. Keep the Shuttrr app open while you run.

No extra Python packages: HTTP uses the standard library, and numpy, torch and Pillow come with ComfyUI.

## Nodes

| Node | What it does |
|---|---|
| **Shuttrr Image** | Text to image with a Shuttrr image model. Width, height, steps, seed, batch size (1 to 8), style, and a LoRA from ComfyUI's `loras` folder with its strength. Returns `images`. |
| **Shuttrr Video** | Text or image to video with a Shuttrr video model. Connect `start_image` for image to video (Wan 2.2 5B). Returns `frames` (`IMAGE`), `video` (`VIDEO`, plugs into Save Video), `audio` and `fps`. |
| **Shuttrr Generate (advanced)** | Every request field for any Shuttrr model, plus extra model settings as JSON (`params_json`). |
| **Shuttrr Unload** | Frees the models Shuttrr keeps in memory, so later ComfyUI nodes get the RAM back. |
| **Shuttrr Memory** | This Mac's memory as Shuttrr sees it, and whether a model fits, as JSON text. |

A `0` in width, height, frames or steps (and `-1` in guidance) means "use Shuttrr's default for this model on
this Mac", which is what the Shuttrr app picks for your chip and memory.

Other things the nodes do for you:
- **Progress and Cancel.** ComfyUI's progress bar follows the Shuttrr job, and Cancel in ComfyUI stops the job in
  Shuttrr within about a second.
- **Memory.** Before a request, the node asks Shuttrr whether the model fits. If it doesn't and
  `free_comfy_models` is on, ComfyUI unloads its own models first. Turn `keep_loaded` off to have Shuttrr free the
  model after the request.
- **Model list.** The model menu lists the models you have downloaded in Shuttrr. Download a new one in the app,
  then press **R** in ComfyUI to refresh.

The example workflow is in [`example_workflows/`](example_workflows/shuttrr_image_and_video.json): drag it into
ComfyUI.

## Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `SHUTTRR_URL` | `http://127.0.0.1:8484` | Where the Shuttrr engine listens. Each node also has a `server_url` field. |
| `SHUTTRR_TOKEN` | none | Bearer token, only needed when Shuttrr runs on another machine with an `api_key` set. |

## Tested

On a 16 GB MacBook Pro M5 with the Shuttrr app open (Shuttrr 0.3.2, ComfyUI 0.46, frontend 1.59):
Z-Image Turbo 768x768 in 39 s and a batch of 2 pictures with the 3D animated style, from a queued prompt and from
the ComfyUI page; Cancel stopped the Shuttrr job in about a second. The video path (Shuttrr mp4 to `IMAGE` frames
and `VIDEO`, saved with Save Video) was checked with a Wan 2.1 clip made by Shuttrr.

## Requirements

- macOS on Apple Silicon, with the Shuttrr app installed and open
- ComfyUI with the V3 node API (2025 or newer)

## Licence

MIT. Shuttrr itself is MIT; each model keeps its own licence, shown in the Shuttrr app before you download it.
