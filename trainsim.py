"""Collect compact, labeled handwriting samples for the math OCR model."""

import csv
from pathlib import Path
from uuid import uuid4
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageChops

DATA_DIR = Path(__file__).resolve().parent / "data" / "handwritten"


def compact_drawing(sketch_data: Any) -> Image.Image:
    """Crop a Gradio drawing and encode it as a small, black-and-white image."""
    if sketch_data is None:
        raise gr.Error("Draw a symbol or expression before saving.")

    image_data = sketch_data.get("composite") if isinstance(sketch_data, dict) else sketch_data
    if image_data is None:
        raise gr.Error("The canvas did not contain an image. Draw again and retry.")

    rgba = Image.fromarray(np.asarray(image_data)).convert("RGBA")
    white_background = Image.new("RGBA", rgba.size, "white")
    grayscale = Image.alpha_composite(white_background, rgba).convert("L")
    black_and_white = grayscale.point(lambda pixel: 0 if pixel < 245 else 255)
    bounds = ImageChops.invert(black_and_white).getbbox()
    if bounds is None:
        raise gr.Error("The canvas is blank. Draw a symbol or expression before saving.")

    cropped = black_and_white.crop(bounds).convert("1")
    padding = 12
    compact = Image.new("1", (cropped.width + padding * 2, cropped.height + padding * 2), 1)
    compact.paste(cropped, (padding, padding))
    return compact


def save_training_sample(
    sketch_data: Any,
    text: str,
    split: str,
    data_dir: Path = DATA_DIR,
) -> str:
    """Save a labeled drawing in the image/LaTeX CSV format used by train.py."""
    label = text.strip()
    if not label:
        raise gr.Error("Enter the exact LaTeX label for this drawing.")
    if split not in {"train", "validation"}:
        raise gr.Error("Choose either the training or validation split.")

    csv_path = data_dir / ("train.csv" if split == "train" else "validation.csv")
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open(newline="", encoding="utf-8") as file:
            header = next(csv.reader(file), None)
        if header != ["image", "text"]:
            raise gr.Error(f"{csv_path} already exists but does not have image,text columns.")

    image = compact_drawing(sketch_data)
    image_name = f"{uuid4().hex}.png"
    image_dir = data_dir / "images" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / image_name
    image.save(image_path, format="PNG", optimize=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new_csv = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if is_new_csv:
            writer.writerow(["image", "text"])
        writer.writerow([(Path("images") / split / image_name).as_posix(), label])

    size_kib = image_path.stat().st_size / 1024
    relative_path = image_path.relative_to(data_dir)
    return f"Saved {split} sample ({size_kib:.1f} KiB): `{relative_path}`"


def main() -> None:
    with gr.Blocks(title="Math Training Sample Collector") as demo:
        gr.Markdown("# Math Training Sample Collector")
        gr.Markdown(
            r"Draw one symbol or a complete expression, then enter its exact LaTeX label. "
            r"Examples: `7`, `+`, `\times`, `\div`, `=`, `x`, `\sqrt{9}`, `\frac{1}{2}`. "
            r"Images are tightly cropped and saved as optimized 1-bit PNGs."
        )
        with gr.Row():
            canvas = gr.Sketchpad(
                label="Draw a symbol or expression",
                type="numpy",
                brush=gr.Brush(default_size=4, colors=["#000000"], color_mode="fixed"),
                height=360,
            )
            with gr.Column():
                label = gr.Textbox(
                    label="Exact LaTeX label",
                    placeholder=r"e.g. \frac{1}{2}",
                )
                split = gr.Radio(
                    choices=[("Training sample", "train"), ("Validation sample", "validation")],
                    value="train",
                    label="Save to",
                )
                save_button = gr.Button("Save sample", variant="primary")
                status = gr.Markdown()
            with gr.Column():
                gr.Markdown(
                    r"""### LaTeX quick reference

Enter the code shown here as the label for what you draw.

| Draw | LaTeX label |
|---|---|
| Digits 0-9 | `0` through `9` |
| Plus | `+` |
| Minus | `-` |
| Multiply | `\times` |
| Divide | `\div` |
| Equals | `=` |
| Variable x | `x` |
| Power (example: x squared) | `x^{2}` |
| Square root of 9 | `\sqrt{9}` |
| One half | `\frac{1}{2}` |
| Parentheses | `(` and `)` |"""
                )

        gr.Markdown(
            f"Samples are saved under `{DATA_DIR}`. Keep validation examples separate "
            "from training examples."
        )
        save_button.click(
            fn=save_training_sample,
            inputs=[canvas, label, split],
            outputs=status,
        )

    demo.launch()


if __name__ == "__main__":
    print('hi')
    main()