from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def main() -> None:
    model_id = "runwayml/stable-diffusion-v1-5"
    device, dtype = get_device_and_dtype()

    print(f"Loading {model_id} on {device} ({dtype})...")
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)

    # Optional memory savers for tighter VRAM
    if device == "cuda":
        pipe.enable_attention_slicing()

    prompts = [
        "A cozy cabin in a snowy pine forest at sunset, cinematic lighting, 4k",
        "Minimalist isometric vector illustration of a coffee shop, warm tones",
        "Futuristic library with glowing bookshelves and floating lanterns, digital art",
    ]

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    generator = torch.Generator(device=device if device != "mps" else "cpu").manual_seed(42)

    for idx, prompt in enumerate(prompts, start=1):
        image = pipe(
            prompt=prompt,
            num_inference_steps=25,
            guidance_scale=7.5,
            generator=generator,
        ).images[0]

        out_path = output_dir / f"image_{idx:02d}.png"
        image.save(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()