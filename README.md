# PRODIGY_GA_02 — Image Generation with Pretrained Models

Generates images from text prompts using `runwayml/stable-diffusion-v1-5` via Hugging Face `diffusers`.

## Files
- `generate_images.py` — Loads Stable Diffusion v1.5 and saves generated images to `outputs/`.
- `outputs/image_01.png`, `image_02.png`, `image_03.png` — Generated images.
- `outputs/prompts.txt` — Prompts and generation settings used for the saved images.

## Usage
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch diffusers transformers accelerate pillow
.\.venv\Scripts\python.exe generate_images.py
```
