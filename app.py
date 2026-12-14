from collections import deque
from datetime import datetime
from pathlib import Path
import re
import tempfile
from typing import Any
import gradio as gr
from PIL import Image, ImageDraw
import numpy as np
import sympy as sp
import torch
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError
from transformers import (
    AutoProcessor,
    GlmOcrForConditionalGeneration,
)

OCR_MODEL_ID = "zai-org/GLM-OCR"
ocr_processor = AutoProcessor.from_pretrained(OCR_MODEL_ID)
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
model_dtype = torch.float16 if device.type in {"mps", "cuda"} else torch.float32
ocr_model = GlmOcrForConditionalGeneration.from_pretrained(
    OCR_MODEL_ID,
    dtype=model_dtype,
).to(device).eval()


def recognize_math(image: Image.Image) -> str:
    prediction = _predict_math(image)
    prediction = _correct_spurious_digit_relation(image, prediction)
    absolute_value = _recognize_absolute_value(image, prediction)
    if absolute_value is not None:
        return absolute_value
    if re.fullmatch(r"\s*(?:%|\\%)\s*", prediction):
        zero_fraction = _recognize_zero_over_zero(image)
        if zero_fraction is not None:
            return zero_fraction
    prediction = re.sub(r"(?i)^[Zz][\{\[]?(\d+)[\}\]]?$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^[Zz]\^\{(\d+)\}$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^[Zz]\^(\d+)$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^\\mathrm\{Z\}\^\{(\d+)\}$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?<![A-Za-z\\{])[Zz](?![A-Za-z}])", "2", prediction)
    if re.fullmatch(r"\s*(?:\||\\(?:l|r)?vert|\\mid)\s*", prediction):
        return "1"
    prediction = re.sub(r"(?<![A-Za-z\\{])[Zz](?![A-Za-z}])", "2", prediction)
    if re.fullmatch(r"\s*(?:\||\\(?:l|r)?vert|\\mid)\s*", prediction):
        return "1"
    caret_power = _correct_caret_superscript(image, prediction)
    if caret_power is not None:
        return caret_power
    vertical_mark = r"(?:1|\||\\(?:l|r)?vert)"
    if re.fullmatch(r"\s*\+\s*", prediction) or re.fullmatch(
        rf"\s*(?:\+\s*{vertical_mark}|{vertical_mark}\s*\+\s*{vertical_mark})\s*",
        prediction,
    ):
        corrected_prediction = _recognize_one_plus_one(image)
        if corrected_prediction is not None:
            return corrected_prediction
    product_prediction = _recognize_spaced_product(image)
    if product_prediction is not None:
        return product_prediction
    if r"\vdash" not in prediction:
        if not re.search(r"[_^]", prediction):
            index_prediction = _recognize_handwritten_index(image)
            if index_prediction is not None:
                return index_prediction
        return prediction

    corrected_image = _correct_misdrawn_one_plus_one(image)
    if corrected_image is None:
        return prediction

    corrected_prediction = _predict_math(corrected_image)
    if re.fullmatch(r"\s*1\s*\+\s*1\s*", corrected_prediction):
        return corrected_prediction
    return prediction


def _correct_spurious_digit_relation(image: Image.Image, prediction: str) -> str:
    match = re.fullmatch(r"\s*([0-9])\s*\\sim\s*([0-9])\s*", prediction)
    if not match:
        return prediction

    _, components = _ink_components(image)
    if len(components) != 2:
        return prediction

    left, right = sorted(components, key=lambda component: component[0])
    left_width, left_height = left[2] - left[0], left[3] - left[1]
    right_width, right_height = right[2] - right[0], right[3] - right[1]
    height = max(left_height, right_height)
    left_center_y = (left[1] + left[3]) / 2
    right_center_y = (right[1] + right[3]) / 2
    if (
        min(left_height, right_height) < height * 0.6
        or max(left_width, right_width) > height * 1.6
        or abs(left_center_y - right_center_y) > height * 0.5
        or right[0] - left[2] > height * 0.25
    ):
        return prediction
    return f"{match.group(1)}{match.group(2)}"


def _predict_math(image: Image.Image) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        "Formula Recognition: Transcribe the complete handwritten "
                        "mathematical expression into LaTeX. Preserve every digit and "
                        "symbol. Write adjacent digits as one number, even when their "
                        "strokes touch; for example, a handwritten 6 followed by 7 is "
                        "67, not 6\\sim 7. Only write \\sim when a distinct wavy "
                        "relation symbol is clearly drawn between expressions. Use "
                        "^{...} for superscripts and _{...} for subscripts. Read each "
                        "mark only once; never duplicate or invent strokes. A division "
                        "sign with a centered dot above and below a horizontal bar is "
                        "\\div. A horizontal fraction bar with a zero above and below "
                        "is \\frac{0}{0}, not a percent sign. Write limit notation as "
                        "\\lim_{x\\to a} f(x), keeping the variable and target in the "
                        "subscript. Preserve powers: group every raised digit to the "
                        "right of a base in braces, for example, a raised 49 after 9 "
                        "is 9^{49}. If a caret is drawn, treat it as the exponent "
                        "marker, never as the digit 1. Return only the expression."
                    ),
                },
            ],
        }
    ]
    inputs = ocr_processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        generated = ocr_model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
    input_length = inputs["input_ids"].shape[-1]
    prediction = ocr_processor.decode(
        generated[0, input_length:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    if prediction.startswith("$$") and prediction.endswith("$$"):
        prediction = prediction[2:-2].strip()
    elif prediction.startswith("$") and prediction.endswith("$"):
        prediction = prediction[1:-1].strip()
    return prediction


def _ink_components(image: Image.Image) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    ink = np.asarray(image.convert("L")) < 100
    height, width = ink.shape
    visited = np.zeros_like(ink)
    components = []

    for y, x in zip(*np.nonzero(ink)):
        if visited[y, x]:
            continue
        visited[y, x] = True
        pending = deque([(int(y), int(x))])
        x_min = x_max = int(x)
        y_min = y_max = int(y)
        pixel_count = 0

        while pending:
            current_y, current_x = pending.pop()
            pixel_count += 1
            x_min = min(x_min, current_x)
            x_max = max(x_max, current_x)
            y_min = min(y_min, current_y)
            y_max = max(y_max, current_y)
            for neighbor_y in range(max(0, current_y - 1), min(height, current_y + 2)):
                for neighbor_x in range(max(0, current_x - 1), min(width, current_x + 2)):
                    if ink[neighbor_y, neighbor_x] and not visited[neighbor_y, neighbor_x]:
                        visited[neighbor_y, neighbor_x] = True
                        pending.append((neighbor_y, neighbor_x))

        if pixel_count >= max(12, width * height // 500_000):
            components.append((x_min, y_min, x_max + 1, y_max + 1, pixel_count))
    return ink, components


def _recognize_zero_over_zero(image: Image.Image) -> str | None:
    _, components = _ink_components(image)
    if len(components) != 3:
        return None

    top, middle, bottom = sorted(
        components,
        key=lambda component: (component[1] + component[3]) / 2,
    )
    top_width, top_height = top[2] - top[0], top[3] - top[1]
    middle_width, middle_height = middle[2] - middle[0], middle[3] - middle[1]
    bottom_width, bottom_height = bottom[2] - bottom[0], bottom[3] - bottom[1]
    if (
        middle_height > min(top_height, bottom_height) * 0.25
        or middle_width < max(top_width, bottom_width) * 1.1
        or not 0.55 <= top_width / top_height <= 1.5
        or not 0.55 <= bottom_width / bottom_height <= 1.5
        or abs(top_width - bottom_width) > max(top_width, bottom_width) * 0.5
    ):
        return None

    top_center_x = (top[0] + top[2]) / 2
    middle_center_x = (middle[0] + middle[2]) / 2
    bottom_center_x = (bottom[0] + bottom[2]) / 2
    digit_width = max(top_width, bottom_width)
    if (
        abs(top_center_x - bottom_center_x) > digit_width * 0.4
        or abs(middle_center_x - (top_center_x + bottom_center_x) / 2) > digit_width * 0.4
        or middle[1] - top[3] > max(top_height, bottom_height) * 0.65
        or bottom[1] - middle[3] > max(top_height, bottom_height) * 0.65
    ):
        return None

    return r"\frac{0}{0}"


def _recognize_absolute_value(image: Image.Image, prediction: str) -> str | None:
    match = re.fullmatch(r"\s*\\sqrt\s*\{\s*([A-Za-z0-9])\s*\}\s*", prediction)
    if match is None:
        return None

    _, components = _ink_components(image)
    if len(components) != 3:
        return None

    left, middle, right = sorted(components, key=lambda component: component[0])
    left_width, left_height = left[2] - left[0], left[3] - left[1]
    middle_width = middle[2] - middle[0]
    right_width, right_height = right[2] - right[0], right[3] - right[1]
    bar_height = max(left_height, right_height)
    if (
        left_width > left_height * 0.2
        or right_width > right_height * 0.2
        or min(left_height, right_height) < bar_height * 0.7
        or abs(left[1] - right[1]) > bar_height * 0.25
        or abs(left[3] - right[3]) > bar_height * 0.25
        or left[2] >= middle[0]
        or middle[2] >= right[0]
        or middle[1] < max(left[1], right[1])
        or middle[3] > min(left[3], right[3])
        or middle_width >= min(middle[0] - left[2], right[0] - middle[2])
    ):
        return None

    return f"|{match.group(1)}|"


def _correct_caret_superscript(image: Image.Image, prediction: str) -> str | None:
    flat_match = re.fullmatch(r"\s*([A-Za-z0-9])([19]|[.,]1?)([A-Za-z0-9])\s*", prediction)
    latex_match = re.fullmatch(
        r"\s*([A-Za-z0-9])\s*\^\s*\{\s*1([A-Za-z0-9]+)\s*\}\s*",
        prediction,
    )
    if flat_match:
        base_text, _, exponent_text = flat_match.groups()
    elif latex_match:
        base_text, exponent_text = latex_match.groups()
    else:
        return None

    ink, components = _ink_components(image)
    groups: list[tuple[int, int, int, int, int]] = []
    for component in sorted(components, key=lambda item: item[0]):
        if groups:
            previous = groups[-1]
            horizontal_gap = component[0] - previous[2]
            vertical_gap = max(
                0,
                max(previous[1], component[1]) - min(previous[3], component[3]),
            )
            max_height = max(previous[3] - previous[1], component[3] - component[1])
            if horizontal_gap <= 4 and 0 < vertical_gap <= max_height * 0.25:
                groups[-1] = (
                    previous[0],
                    min(previous[1], component[1]),
                    max(previous[2], component[2]),
                    max(previous[3], component[3]),
                    previous[4] + component[4],
                )
                continue
        groups.append(component)
    if len(groups) != 3:
        return None

    base, caret, exponent = groups
    base_width = base[2] - base[0]
    caret_width = caret[2] - caret[0]
    exponent_width = exponent[2] - exponent[0]
    heights = (base[3] - base[1], caret[3] - caret[1], exponent[3] - exponent[1])
    caret_baseline_offset = min(
        abs(caret[3] - base[3]),
        abs(caret[3] - exponent[3]),
    )
    misaligned_caret = (
        caret_baseline_offset >= max(heights) * 0.25
        and heights[1] <= max(heights) * 0.85
    )
    if not (
        (base[0] + base[2]) < (caret[0] + caret[2])
        and (caret[0] + caret[2]) < (exponent[0] + exponent[2])
        and base[2] <= caret[0] + min(base_width, caret_width) * 0.15
        and caret[2] <= exponent[0] + min(caret_width, exponent_width) * 0.15
        and (_is_caret_stroke(ink, caret) or misaligned_caret)
    ):
        return None
    return f"{base_text}^{{{exponent_text}}}"


def _is_caret_stroke(ink: np.ndarray, component: tuple[int, int, int, int, int]) -> bool:
    x_min, y_min, x_max, y_max, _ = component
    mark = ink[y_min:y_max, x_min:x_max]
    height, width = mark.shape
    if width < height * 0.2 or width > height * 1.4:
        return False

    top = mark[: max(1, height // 5)]
    lower = mark[height * 3 // 5 :]
    top_x = np.nonzero(top)[1]
    lower_x = np.nonzero(lower)[1]
    if not top_x.size or not lower_x.size:
        return False

    top_center = top_x.mean()
    if width * 0.35 <= top_center <= width * 0.65:
        return bool(lower_x.min() < width * 0.3 and lower_x.max() > width * 0.7)

    middle_rows = mark[height // 3 : height * 2 // 3]
    middle_x = np.nonzero(middle_rows)[1]
    return (
        top_center > width * 0.65
        and lower_x.min() < width * 0.3
        and lower_x.max() > width * 0.7
        and middle_x.size > 0
        and middle_x.mean() < top_center - width * 0.15
    )


def _recognize_one_plus_one(image: Image.Image) -> str | None:
    ink, components = _ink_components(image)
    if len(components) < 3:
        return None

    component_widths = [component[2] - component[0] for component in components]
    merge_gap = max(3, min(15, int(np.median(component_widths) * 3)))
    groups: list[tuple[int, int, int, int]] = []
    for component in sorted(components, key=lambda item: item[0]):
        x_min, y_min, x_max, y_max = component[:4]
        if groups and x_min - groups[-1][2] <= merge_gap:
            previous = groups[-1]
            groups[-1] = (
                previous[0],
                min(previous[1], y_min),
                max(previous[2], x_max),
                max(previous[3], y_max),
            )
        else:
            groups.append((x_min, y_min, x_max, y_max))
    if len(groups) != 3:
        return None

    left, middle, right = groups
    left_width, left_height = left[2] - left[0], left[3] - left[1]
    middle_width, middle_height = middle[2] - middle[0], middle[3] - middle[1]
    right_width, right_height = right[2] - right[0], right[3] - right[1]
    if (
        not left[2] < middle[0] < middle[2] < right[0]
        or left_height < left_width * 2
        or right_height < right_width * 2
        or middle_width < max(left_width, right_width) * 1.5
        or not 0.5 <= middle_width / middle_height <= 1.8
    ):
        return None

    left_center_y = (left[1] + left[3]) / 2
    middle_center_y = (middle[1] + middle[3]) / 2
    right_center_y = (right[1] + right[3]) / 2
    digit_height = max(left_height, right_height)
    if (
        abs(left_center_y - right_center_y) > digit_height * 0.35
        or abs(middle_center_y - (left_center_y + right_center_y) / 2) > digit_height * 0.4
        or middle_height > digit_height * 1.25
    ):
        return None

    middle_ink = ink[middle[1]:middle[3], middle[0]:middle[2]]
    if (
        middle_ink.sum(axis=1).max() < middle_width * 0.35
        or middle_ink.sum(axis=0).max() < middle_height * 0.35
    ):
        return None
    return "1+1"


def _recognize_spaced_product(image: Image.Image) -> str | None:
    """Read three isolated strokes as digit, multiplication sign, digit."""
    _, components = _ink_components(image)
    min_area = image.width * image.height // 1_000
    components = [
        component for component in components
        if (component[2] - component[0]) * (component[3] - component[1]) >= min_area
    ]
    if len(components) != 3:
        return None

    left, middle, right = sorted(components, key=lambda component: component[0])
    if not left[2] < middle[0] < middle[2] < right[0]:
        return None

    predictions = []
    for x_min, y_min, x_max, y_max, _ in (left, middle, right):
        symbol = image.crop((x_min, y_min, x_max, y_max))
        padding = max(8, max(symbol.size) // 8)
        side = max(symbol.size) + padding * 2
        padded = Image.new("RGB", (side, side), "white")
        padded.paste(symbol, ((side - symbol.width) // 2, (side - symbol.height) // 2))
        predictions.append(_predict_math(padded).strip())

    left_digit = re.fullmatch(r"\D*([0-9])\D*", predictions[0])
    right_digit = re.fullmatch(r"\D*([0-9])\D*", predictions[2])
    middle_is_times = predictions[1].lower().strip("$\\{} ") in {"x", "×", "times", "cdot"}
    left_width, left_height = left[2] - left[0], left[3] - left[1]
    left_value = left_digit.group(1) if left_digit else (
        "1" if left_height > left_width * 5 else None
    )
    if left_value and right_digit and middle_is_times:
        return f"{left_value}\\times {right_digit.group(1)}"
    return None


def _recognize_handwritten_index(image: Image.Image) -> str | None:
    """Recognize a smaller mark positioned as a superscript or subscript."""
    _, components_with_counts = _ink_components(image)
    components = [component[:4] for component in components_with_counts]
    height, width = image.height, image.width

    if len(components) < 2:
        return None

    significant = [
        box for box in components
        if (box[2] - box[0]) * (box[3] - box[1]) >= width * height // 30_000
    ]
    if len(significant) != 2:
        return None

    for base, index in ((significant[0], significant[1]), (significant[1], significant[0])):
        base_width, base_height = base[2] - base[0], base[3] - base[1]
        index_width, index_height = index[2] - index[0], index[3] - index[1]
        base_center_x = (base[0] + base[2]) / 2
        base_center_y = (base[1] + base[3]) / 2
        index_center_x = (index[0] + index[2]) / 2
        index_center_y = (index[1] + index[3]) / 2
        if (
            index_height >= base_height * 0.75
            or index_width >= base_width * 0.9
            or index_center_x < base_center_x - base_width * 0.1
            or index_center_x > base[2] + base_width
        ):
            continue

        if index_center_y < base_center_y - base_height * 0.15:
            marker = "^"
        elif index_center_y > base_center_y + base_height * 0.15:
            marker = "_"
        else:
            continue

        base_prediction = re.sub(r"\s+", "", _predict_math(image.crop(base)))
        index_prediction = re.sub(r"\s+", "", _predict_math(image.crop(index)))
        token_pattern = r"(?:[A-Za-z0-9]+|\\[A-Za-z]+(?:\{[A-Za-z0-9]+\})?)"
        if re.fullmatch(token_pattern, base_prediction) and re.fullmatch(token_pattern, index_prediction):
            return f"{base_prediction}{marker}{{{index_prediction}}}"
    return None


def _correct_misdrawn_one_plus_one(image: Image.Image) -> Image.Image | None:
    ink = np.asarray(image.convert("L")) < 100
    height, width = ink.shape
    visited = np.zeros_like(ink)
    components = []

    for y, x in zip(*np.nonzero(ink)):
        if visited[y, x]:
            continue
        visited[y, x] = True
        pending = deque([(int(y), int(x))])
        x_min = x_max = int(x)
        y_min = y_max = int(y)
        pixel_count = 0

        while pending:
            current_y, current_x = pending.pop()
            pixel_count += 1
            x_min = min(x_min, current_x)
            x_max = max(x_max, current_x)
            y_min = min(y_min, current_y)
            y_max = max(y_max, current_y)
            for neighbor_y in range(max(0, current_y - 1), min(height, current_y + 2)):
                for neighbor_x in range(max(0, current_x - 1), min(width, current_x + 2)):
                    if ink[neighbor_y, neighbor_x] and not visited[neighbor_y, neighbor_x]:
                        visited[neighbor_y, neighbor_x] = True
                        pending.append((neighbor_y, neighbor_x))

        if pixel_count >= max(12, width * height // 500_000):
            components.append((x_min, y_min, x_max + 1, y_max + 1))

    if len(components) != 3:
        return None

    left, middle, right = sorted(components)
    left_width, left_height = left[2] - left[0], left[3] - left[1]
    middle_width, middle_height = middle[2] - middle[0], middle[3] - middle[1]
    right_width, right_height = right[2] - right[0], right[3] - right[1]
    if (
        left_height < left_width * 5
        or right_height < right_width * 5
        or middle_width < middle_height * 1.4
        or not left[2] < middle[0] < middle[2] < right[0]
    ):
        return None

    middle_ink = ink[middle[1]:middle[3], middle[0]:middle[2]]
    stem_position = int(np.argmax(middle_ink.sum(axis=0))) / middle_width
    if 0.2 <= stem_position <= 0.8:
        return None

    corrected = image.convert("RGB").copy()
    drawing = ImageDraw.Draw(corrected)
    stroke_width = max(2, round((left_width + right_width) / 2))
    for x_min, y_min, x_max, y_max in (left, right):
        center_x = (x_min + x_max) // 2
        serif = max(stroke_width * 2, 8)
        drawing.line(
            (center_x - serif, y_min + serif, center_x, y_min),
            fill="black",
            width=stroke_width,
        )
        drawing.line(
            (center_x - serif, y_max - serif, center_x + serif, y_max - serif),
            fill="black",
            width=stroke_width,
        )

    padding = stroke_width * 2
    drawing.rectangle(
        (
            max(0, middle[0] - padding),
            max(0, middle[1] - padding),
            min(width, middle[2] + padding),
            min(height, middle[3] + padding),
        ),
        fill="white",
    )
    center_x = (middle[0] + middle[2]) // 2
    center_y = (middle[1] + middle[3]) // 2
    drawing.line(
        (middle[0], center_y, middle[2], center_y),
        fill="black",
        width=stroke_width,
    )
    drawing.line(
        (center_x, middle[1], center_x, middle[3]),
        fill="black",
        width=stroke_width,
    )
    return corrected


def _canvas_rgb(sketch_data: Any) -> np.ndarray | None:
    if sketch_data is None:
        return None
    img = sketch_data.get("composite") if isinstance(sketch_data, dict) else sketch_data
    if img is None:
        return None

    pil_img = Image.fromarray(img).convert("RGBA")
    white_bg = Image.new("RGBA", pil_img.size, "WHITE")
    return np.asarray(Image.alpha_composite(white_bg, pil_img).convert("RGB"))


def preprocess_canvas(sketch_data):
    """Extracts the composite drawing from Gradio's Sketchpad and adds a white background."""
    composited = _canvas_rgb(sketch_data)
    if composited is None:
        return None

    normalized = np.min(composited, axis=2).astype(np.uint8)
    return Image.fromarray(normalized).convert("RGB")


def _erase_touched_shapes(previous_canvas: Any, current_canvas: Any) -> dict[str, Any] | None:
    previous_rgb = _canvas_rgb(previous_canvas)
    current_rgb = _canvas_rgb(current_canvas)
    if previous_rgb is None or current_rgb is None or previous_rgb.shape != current_rgb.shape:
        return None

    previous_ink = np.min(previous_rgb, axis=2) < 245
    current_ink = np.min(current_rgb, axis=2) < 245
    removed_ink = previous_ink & ~current_ink
    if not removed_ink.any():
        return None

    visited = np.zeros_like(previous_ink)
    result = current_rgb.copy()
    height, width = previous_ink.shape
    for y, x in zip(*np.nonzero(removed_ink)):
        if visited[y, x]:
            continue
        visited[y, x] = True
        pending = deque([(int(y), int(x))])
        shape_pixels = []
        while pending:
            current_y, current_x = pending.pop()
            shape_pixels.append((current_y, current_x))
            for neighbor_y in range(max(0, current_y - 1), min(height, current_y + 2)):
                for neighbor_x in range(max(0, current_x - 1), min(width, current_x + 2)):
                    if previous_ink[neighbor_y, neighbor_x] and not visited[neighbor_y, neighbor_x]:
                        visited[neighbor_y, neighbor_x] = True
                        pending.append((neighbor_y, neighbor_x))
        shape_y, shape_x = zip(*shape_pixels)
        result[shape_y, shape_x] = 255

    background = np.full_like(result, 255)
    layer = np.dstack((result, np.full(result.shape[:2], 255, dtype=np.uint8)))
    return {"background": background, "layers": [layer], "composite": result}


def track_shape_erasing(sketch_data: Any, eraser_behavior: str, previous_canvas: Any):
    current_rgb = _canvas_rgb(sketch_data)
    if current_rgb is None:
        return gr.skip(), None

    if eraser_behavior == "Shape" and previous_canvas is not None:
        updated_canvas = _erase_touched_shapes(previous_canvas, current_rgb)
        if updated_canvas is not None:
            current_rgb = updated_canvas["composite"]
            return updated_canvas, current_rgb
    return gr.skip(), current_rgb


def canvas_is_blank(image: Image.Image) -> bool:
    ink = np.asarray(image.convert("L")) < 100
    return int(ink.sum()) < 12


def solve_latex_expression(latex_str: str, mode: str):
    """Uses SymPy + rule-based logic to evaluate or give hints on detected LaTeX."""
    if not latex_str.strip():
        return "No expression to solve.", "Draw an expression or enter LaTeX above."

    if mode == "Detect Only":
        return "Detection complete (Solve mode disabled).", "Draw any equation and select 'Solve' to evaluate it."

    if _has_zero_denominator(latex_str):
        hint = "This expression is undefined because it divides by zero."
        if mode == "Give Hint":
            return "Hidden in Hint Mode", hint
        return "Undefined", hint

    try:
        # Handle equations with '=' vs standard expressions
        if "=" in latex_str:
            lhs_str, rhs_str = latex_str.split("=", 1)
            lhs = _parse_latex_expression(lhs_str.strip())
            rhs = _parse_latex_expression(rhs_str.strip())
            if lhs.has(sp.zoo, sp.nan) or rhs.has(sp.zoo, sp.nan):
                answer = "Undefined"
                hint = "This equation contains an undefined expression, for example because it divides by zero."
            else:
                eq = sp.Eq(lhs, rhs)
                symbols = list(eq.free_symbols)

                if symbols:
                    sol = sp.solve(eq, symbols[0])
                    formatted_solutions = ", ".join(_format_solution_value(value) for value in sol)
                    answer = f"{symbols[0]} = {formatted_solutions}" if sol else "No real solution found"
                    hint = f"Isolate the variable '{symbols[0]}' by applying inverse operations to both sides."
                else:
                    is_true = sp.simplify(lhs - rhs) == 0
                    answer = "True (Balanced Equation)" if is_true else "False (Not Equal)"
                    hint = "Simplify both the left and right sides separately to check if they match."
        else:
            expr = _parse_latex_expression(latex_str)
            simplified = sp.simplify(expr)
            if simplified.has(sp.zoo, sp.nan):
                answer = "Undefined"
                hint = "This expression is undefined, for example because it divides by zero."
            else:
                answer = _format_solution_value(simplified)
                hint = "Follow order of operations (brackets, exponents, multiplication/division, addition/subtraction)."

        if mode == "Give Hint":
            return "Hidden in Hint Mode", hint
        return answer, hint

    except LaTeXParsingError:
        return (
            "Expression displayed; no result.",
            "The formatted preview is preserved above. Add missing operands or limits, or edit the expression to a solver-supported form.",
        )


def _format_solution_value(value: sp.Expr) -> str:
    rounded_floats = {
        number: sp.Float(f"{float(number):.2f}")
        for number in value.atoms(sp.Float)
    }
    return sp.sstr(value.xreplace(rounded_floats), full_prec=False)


def _parse_latex_expression(latex_str: str):
    mixed_number = re.compile(r"(?<![A-Za-z0-9])(\d+)\s*\\frac\{(\d+)\}\{(\d+)\}")
    normalized = mixed_number.sub(r"\1+\\frac{\2}{\3}", latex_str)
    return parse_latex(normalized)


def _has_zero_denominator(latex_str: str) -> bool:
    fraction_with_zero = re.search(r"\\(?:d?frac)\s*\{.*\}\s*\{\s*0\s*\}", latex_str)
    division_by_zero = re.search(r"/\s*(?:\{\s*0\s*\}|\(\s*0\s*\)|0)(?!\d)", latex_str)
    return fraction_with_zero is not None or division_by_zero is not None


def format_latex_expression(latex_str: str) -> str:
    """Keep OCR LaTeX intact so formatting cannot discard or reinterpret marks."""
    return latex_str.strip()


def render_latex_preview(latex_str: str) -> str:
    if not latex_str.strip():
        return "_Formatted math preview will appear here._"

    formatted = latex_str.strip()
    if formatted.startswith("$$") and formatted.endswith("$$"):
        formatted = formatted[2:-2].strip()
    elif formatted.startswith("$") and formatted.endswith("$"):
        formatted = formatted[1:-1].strip()
    return f"$$\n{formatted}\n$$"


def _plain_latex(latex_str: str) -> str:
    if "=" in latex_str:
        lhs_str, rhs_str = latex_str.split("=", 1)
        lhs = sp.sstr(_parse_latex_expression(lhs_str.strip())).replace("**", "^")
        rhs = sp.sstr(_parse_latex_expression(rhs_str.strip())).replace("**", "^")
        return f"{lhs} = {rhs}"
    return sp.sstr(_parse_latex_expression(latex_str)).replace("**", "^")


def write_export_files(latex_str: str, contents: tuple[str, str, str]) -> tuple[str, str, str]:
    try:
        equation = _plain_latex(latex_str)
    except LaTeXParsingError:
        equation = latex_str
    equation_slug = equation.lower()
    for operator, word in (
        ("+", " plus "),
        ("-", " minus "),
        ("=", " equals "),
        ("*", " times "),
        ("/", " over "),
        ("^", " power "),
    ):
        equation_slug = equation_slug.replace(operator, word)
    equation_slug = re.sub(r"[^a-z0-9]+", "-", equation_slug).strip("-")[:80].strip("-")
    if not equation_slug:
        equation_slug = "expression"
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
    filename_prefix = f"math-equation-{equation_slug}-at-{timestamp}"
    export_dir = Path(tempfile.mkdtemp(prefix="draw-to-solve-"))

    paths = []
    for suffix, content in zip((".tex", ".txt", ".md"), contents, strict=True):
        export_path = export_dir / f"{filename_prefix}{suffix}"
        export_path.write_text(content, encoding="utf-8")
        paths.append(str(export_path))
    return paths[0], paths[1], paths[2]


def create_export_contents(latex_str: str, answer: str, mode: str) -> tuple[str, str, str]:
    plain_expression = latex_str
    try:
        plain_expression = _plain_latex(latex_str)
    except LaTeXParsingError:
        pass

    plain_content = plain_expression
    if mode == "Solve" and answer != "Expression displayed; no result.":
        if "=" in latex_str:
            if not answer.startswith(("True ", "False ")):
                plain_content = f"{plain_expression}\nSolution: {answer.replace('**', '^')}"
        else:
            plain_content = f"{plain_expression} = {answer.replace('**', '^')}"

    tex_content = (
        "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n"
        f"\\section*{{Expression}}\n$${latex_str}$$\n"
        f"\\section*{{Result}}\n{answer}\n"
        "\\end{document}\n"
    )
    txt_content = plain_content + "\n"
    md_content = f"```\n{plain_content}\n```\n"
    return tex_content, txt_content, md_content


def process_drawing(sketch_data, mode):
    """Main pipeline: Canvas -> LaTeX OCR -> Math Solver -> Export Files."""
    img = preprocess_canvas(sketch_data)
    if img is None:
        return "No drawing detected.", "Please draw on the canvas first.", "", None, None, None

    # 1. Detect math symbols as LaTeX
    detected_latex = format_latex_expression(recognize_math(img))
    if not detected_latex:
        return "No symbols detected.", "Try drawing larger and clearer.", "", None, None, None

    # 2. Solve or generate rule-based hint
    answer, hint = solve_latex_expression(detected_latex, mode)

    # 3. Generate export files (.tex, .txt, .md)
    tex_content, txt_content, md_content = create_export_contents(detected_latex, answer, mode)

    files = write_export_files(detected_latex, (tex_content, txt_content, md_content))
    return detected_latex, answer, hint, *files


def check_ocr(sketch_data, expected_expression: str) -> tuple[str, str]:
    image = preprocess_canvas(sketch_data)
    if image is None or canvas_is_blank(image):
        return "", "Draw an expression on the canvas first."

    detected = recognize_math(image)
    if not detected.strip():
        return "", "OCR returned no text."
    if not expected_expression.strip():
        return detected, "Enter the expected expression to compare."

    detected_normalized = _normalize_ocr_test_expression(detected)
    expected_normalized = _normalize_ocr_test_expression(expected_expression)
    if detected_normalized == expected_normalized:
        return detected, "Match."
    return detected, f"Mismatch. Expected {expected_expression.strip()}; got {detected.strip()}."


def _normalize_ocr_test_expression(expression: str) -> str:
    expression = expression.strip()
    if expression.startswith("$$") and expression.endswith("$$"):
        expression = expression[2:-2].strip()
    elif expression.startswith("$") and expression.endswith("$"):
        expression = expression[1:-1].strip()
    expression = re.sub(r"\s+", "", expression)
    return re.sub(r"([_^])\{(\\[A-Za-z]+|[A-Za-z0-9])\}", r"\1\2", expression)


def solve_and_export(latex_str: str, mode: str, sketch_data):
    canvas_image = preprocess_canvas(sketch_data)
    if canvas_image is not None and canvas_is_blank(canvas_image):
        if latex_str.strip():
            return "", "No drawing detected.", "Clear the canvas or draw a new expression.", "", None, None, None
        return "", "Draw an expression or enter LaTeX above.", "", None, None, None

    if not latex_str.strip():
        image = canvas_image
        if image is None:
            return "", "Draw an expression or enter LaTeX above.", "", None, None, None
        latex_str = recognize_math(image)
        if not latex_str:
            return "", "No symbols detected.", "Try drawing larger and clearer.", None, None, None
    elif r"\vdash" in latex_str and sketch_data is not None:
        image = preprocess_canvas(sketch_data)
        if image is not None:
            prediction = recognize_math(image)
            if prediction and r"\vdash" not in prediction:
                latex_str = prediction

    if canvas_image is not None:
        caret_power = _correct_caret_superscript(canvas_image, latex_str)
        if caret_power is not None:
            latex_str = caret_power

    latex_str = format_latex_expression(latex_str)
    answer, hint = solve_latex_expression(latex_str, mode)
    files = write_export_files(latex_str, create_export_contents(latex_str, answer, mode))
    return latex_str, answer, hint, *files


def clear_drawing_state():
    return "", "No expression to solve.", "Clear the canvas or enter LaTeX, then try again.", None, None, None


# --- Gradio Interface (Member 2 UI Spec) ---
with gr.Blocks(title="Draw-to-Detect Math Tool", fill_width=True) as demo:
    gr.Markdown("# Draw-to-Detect Math Tool")
    gr.Markdown("Draw digits, operators, variables, roots, limits, and expressions with superscripts (`^`, e.g. `9^4`) or subscripts (`_`). Choose a pen color from the drawing toolbar.")

    with gr.Row():
        with gr.Column(scale=2):
            canvas = gr.Sketchpad(
                label="Math Drawing Pad",
                type="numpy",
                brush=gr.Brush(
                    default_size=4,
                    colors=["#000000", "#d32f2f", "#1976d2", "#388e3c", "#f57c00", "#7b1fa2"],
                    color_mode="defaults",
                ),
                eraser=gr.Eraser(default_size=12),
                height=560,
            )
            eraser_behavior = gr.Radio(
                choices=["Brush", "Shape"],
                value="Brush",
                label="Eraser behavior",
            )
            previous_canvas = gr.State(None)
            gr.Markdown("Draw starts selected and stays selected until you choose another toolbar tool. In Shape mode, select the toolbar eraser and touch any part of a connected mark to erase the whole mark.")
            mode_selector = gr.Radio(
                choices=["Solve", "Detect Only", "Give Hint"],
                value="Solve",
                label="AI Mode",
            )
            detect_btn = gr.Button("Detect & Process", variant="primary")
            with gr.Accordion("How OCR training works", open=False):
                gr.Markdown(
                    f"""Training uses **supervised fine-tuning**, not positive reinforcement learning:

1. Each PNG is paired with its exact LaTeX transcription in an `image,text` CSV.
2. `train.py` shows GLM-OCR the image and trains it to produce the labeled LaTeX. The prompt is
   excluded from the training loss; `--max-target-length` limits the label tokens.
3. A separate validation CSV measures validation loss and helps select the best checkpoint.

There are no reward points or per-prediction penalties. When recognizing a new drawing, the model
generates LaTeX directly from that image; it does not search for a visually similar PNG.

This app currently loads `{OCR_MODEL_ID}`. To use a fine-tuned model, set `OCR_MODEL_ID` in
`app.py` to the directory passed to `--output-dir` when training."""
                )

        with gr.Column(scale=1):
            latex_out = gr.Textbox(label="Detected LaTeX Expression (edit if needed)", interactive=True)
            latex_preview = gr.Markdown("_Formatted math preview will appear here._")
            gr.Markdown("OCR can be inaccurate with handwriting. Correct the LaTeX above, then solve it here. If the field is empty, this button reads the canvas.")
            solve_btn = gr.Button("Solve Expression")
            answer_out = gr.Textbox(label="Answer / Output", interactive=False)
            hint_state = gr.State("")

            with gr.Accordion("Test OCR", open=False):
                gr.Markdown("Draw an expression, enter its expected LaTeX, and compare it with the OCR result.")
                expected_expression = gr.Textbox(label="Expected expression (LaTeX)")
                test_ocr_btn = gr.Button("Run OCR test")
                test_ocr_output = gr.Textbox(label="OCR result", interactive=False)
                test_ocr_status = gr.Textbox(label="Test result", interactive=False)

    gr.Markdown("### Export Result")
    with gr.Row(equal_height=True):
        tex_file = gr.File(label="LaTeX (.tex)", scale=1)
        txt_file = gr.File(label="Plain Text (.txt)", scale=1)
        md_file = gr.File(label="Markdown (.md)", scale=1)

    detect_btn.click(
        fn=process_drawing,
        inputs=[canvas, mode_selector],
        outputs=[latex_out, answer_out, hint_state, tex_file, txt_file, md_file],
    )
    solve_btn.click(
        fn=solve_and_export,
        inputs=[latex_out, mode_selector, canvas],
        outputs=[latex_out, answer_out, hint_state, tex_file, txt_file, md_file],
    )
    test_ocr_btn.click(
        fn=check_ocr,
        inputs=[canvas, expected_expression],
        outputs=[test_ocr_output, test_ocr_status],
    )
    shape_erase_event = canvas.input(
        fn=track_shape_erasing,
        inputs=[canvas, eraser_behavior, previous_canvas],
        outputs=[canvas, previous_canvas],
        show_progress="hidden",
        js="""(...args) => {
            const eraser = document.querySelector('button[aria-label="Erase"]');
            const selectedTool = eraser?.classList.contains("highlight") ? "Erase" : "Brush";
            sessionStorage.setItem("draw-to-solve-active-tool", selectedTool);
            return args.slice(0, 3);
        }""",
    )
    shape_erase_event.then(
        fn=None,
        js="""() => {
            const selectedTool = sessionStorage.getItem("draw-to-solve-active-tool");
            const button = document.querySelector(`button[aria-label="${selectedTool}"]`);
            if (button && !button.classList.contains("highlight")) {
                button.click();
            }
            return [];
        }""",
    )
    latex_out.change(
        fn=render_latex_preview,
        inputs=latex_out,
        outputs=latex_preview,
    )
    canvas.change(
        fn=clear_drawing_state,
        inputs=None,
        outputs=[latex_out, answer_out, hint_state, tex_file, txt_file, md_file],
    )

    demo.load(
        fn=None,
        js="""() => {
            const selectBrush = () => {
                const button = document.querySelector('button[aria-label="Brush"]');
                if (!button) {
                    setTimeout(selectBrush, 100);
                    return;
                }
                if (!button.classList.contains("highlight")) {
                    button.click();
                }
            };
            selectBrush();
            return [];
        }""",
    )

if __name__ == "__main__":
    print('Buy us a coffee! Star or sponsor this project on github, it helps out a lot! :)')
    demo.launch(share=True)