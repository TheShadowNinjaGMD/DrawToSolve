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
    prediction = re.sub(r"(?i)^[Zz][\{\[]?(\d+)[\}\]]?$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^[Zz]\^\{(\d+)\}$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^[Zz]\^(\d+)$", lambda match: r"2^{%s}" % match.group(1), prediction)
    prediction = re.sub(r"(?i)^\\mathrm\{Z\}\^\{(\d+)\}$", lambda match: r"2^{%s}" % match.group(1), prediction)
    if re.fullmatch(r"\s*\+\s*\|\s*", prediction):
        corrected_prediction = _recognize_one_plus_one(image)
        if corrected_prediction is not None:
            return corrected_prediction
    product_prediction = _recognize_spaced_product(image)
    if product_prediction is not None:
        return product_prediction
    exponent_prediction = _recognize_handwritten_power(image)
    if exponent_prediction is not None:
        return exponent_prediction
    if r"\vdash" not in prediction:
        return prediction

    corrected_image = _correct_misdrawn_one_plus_one(image)
    if corrected_image is None:
        return prediction

    corrected_prediction = _predict_math(corrected_image)
    if re.fullmatch(r"\s*1\s*\+\s*1\s*", corrected_prediction):
        return corrected_prediction
    return prediction


def _predict_math(image: Image.Image) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Formula Recognition:"},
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
    return ocr_processor.decode(
        generated[0],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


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


def _recognize_one_plus_one(image: Image.Image) -> str | None:
    ink, components = _ink_components(image)
    if len(components) != 3:
        return None

    left, middle, right = sorted(components, key=lambda component: component[0])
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
        middle_ink.sum(axis=1).max() < middle_width * 0.6
        or middle_ink.sum(axis=0).max() < middle_height * 0.6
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


def _recognize_handwritten_power(image: Image.Image) -> str | None:
    """Recognize a digit with a smaller digit written in superscript position."""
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

    upper, lower = sorted(significant, key=lambda box: (box[1], box[0]))
    upper_width = upper[2] - upper[0]
    upper_height = upper[3] - upper[1]
    lower_width = lower[2] - lower[0]
    lower_height = lower[3] - lower[1]

    upper_center = (upper[0] + upper[2]) / 2
    lower_center = (lower[0] + lower[2]) / 2
    vertically_above = upper[3] < lower[1]
    horizontally_related = abs(upper_center - lower_center) < max(lower_width, upper_width) * 1.5
    smaller_exponent = upper_height < lower_height * 0.75 and upper_width < lower_width * 0.9

    if vertically_above and horizontally_related and smaller_exponent:
        lower_digits = re.findall(r"\d", _predict_math(image.crop(lower)))
        upper_digits = re.findall(r"\d", _predict_math(image.crop(upper)))
        lower_prediction = _predict_math(image.crop(lower)).strip().upper()
        upper_prediction = _predict_math(image.crop(upper)).strip().upper()
        lower_digit = lower_digits[0] if lower_digits else ("2" if lower_prediction in {"Z", "ZZ"} else "")
        upper_digit = upper_digits[0] if upper_digits else ""
        if lower_digit and upper_digit:
            return f"{lower_digit}^{{{upper_digit}}}"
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


def preprocess_canvas(sketch_data):
    """Extracts the composite drawing from Gradio's Sketchpad and adds a white background."""
    if sketch_data is None:
        return None
    img = sketch_data.get("composite") if isinstance(sketch_data, dict) else sketch_data
    if img is None:
        return None

    pil_img = Image.fromarray(img).convert("RGBA")
    white_bg = Image.new("RGBA", pil_img.size, "WHITE")
    composited = Image.alpha_composite(white_bg, pil_img).convert("RGB")
    normalized = np.min(np.asarray(composited), axis=2).astype(np.uint8)
    return Image.fromarray(normalized).convert("RGB")


def canvas_is_blank(image: Image.Image) -> bool:
    ink = np.asarray(image.convert("L")) < 100
    return int(ink.sum()) < 12


def solve_latex_expression(latex_str: str, mode: str):
    """Uses SymPy + rule-based logic to evaluate or give hints on detected LaTeX."""
    if not latex_str.strip():
        return "No expression to solve.", "Draw an expression or enter LaTeX above."

    if mode == "Detect Only":
        return "Detection complete (Solve mode disabled).", "Draw any equation and select 'Solve' to evaluate it."

    try:
        # Handle equations with '=' vs standard expressions
        if "=" in latex_str:
            lhs_str, rhs_str = latex_str.split("=", 1)
            lhs = parse_latex(lhs_str.strip())
            rhs = parse_latex(rhs_str.strip())
            eq = sp.Eq(lhs, rhs)
            symbols = list(eq.free_symbols)

            if symbols:
                sol = sp.solve(eq, symbols[0])
                answer = f"{symbols[0]} = {', '.join(map(str, sol))}" if sol else "No real solution found"
                hint = f"Isolate the variable '{symbols[0]}' by applying inverse operations to both sides."
            else:
                is_true = sp.simplify(lhs - rhs) == 0
                answer = "True (Balanced Equation)" if is_true else "False (Not Equal)"
                hint = "Simplify both the left and right sides separately to check if they match."
        else:
            expr = parse_latex(latex_str)
            simplified = sp.simplify(expr)
            answer = str(simplified)
            hint = "Follow order of operations (brackets, exponents, multiplication/division, addition/subtraction)."

        if mode == "Give Hint":
            return "Hidden in Hint Mode", hint
        return answer, hint

    except LaTeXParsingError:
        return "Could not read the detected LaTeX.", "Correct the LaTeX above and click 'Solve Expression'."


def format_latex_expression(latex_str: str) -> str:
    """Normalize parseable OCR LaTeX while preserving unparseable text for correction."""
    latex_str = latex_str.strip()
    if "=" in latex_str:
        lhs_str, rhs_str = latex_str.split("=", 1)
        try:
            lhs = parse_latex(lhs_str.strip())
            rhs = parse_latex(rhs_str.strip())
        except LaTeXParsingError:
            return latex_str
        formatted = f"{sp.latex(lhs)} = {sp.latex(rhs)}"
    else:
        try:
            formatted = sp.latex(parse_latex(latex_str))
        except LaTeXParsingError:
            return latex_str
    if r"\times" in latex_str:
        formatted = formatted.replace(r"\cdot", r"\times")
    return formatted


def render_latex_preview(latex_str: str) -> str:
    if not latex_str.strip():
        return "_Formatted math preview will appear here._"

    try:
        if "=" in latex_str:
            lhs_str, rhs_str = latex_str.split("=", 1)
            lhs = sp.latex(parse_latex(lhs_str.strip()))
            rhs = sp.latex(parse_latex(rhs_str.strip()))
            formatted = f"{lhs} = {rhs}"
        else:
            formatted = sp.latex(parse_latex(latex_str))
    except LaTeXParsingError:
        return "_Could not render this LaTeX. Check the expression above._"

    if r"\times" in latex_str:
        formatted = formatted.replace(r"\cdot", r"\times")
    return f"$$\n{formatted}\n$$"


def _plain_latex(latex_str: str) -> str:
    if "=" in latex_str:
        lhs_str, rhs_str = latex_str.split("=", 1)
        lhs = sp.sstr(parse_latex(lhs_str.strip())).replace("**", "^")
        rhs = sp.sstr(parse_latex(rhs_str.strip())).replace("**", "^")
        return f"{lhs} = {rhs}"
    return sp.sstr(parse_latex(latex_str)).replace("**", "^")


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
    if mode == "Solve" and not answer.startswith("Could not"):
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

    latex_str = format_latex_expression(latex_str)
    answer, hint = solve_latex_expression(latex_str, mode)
    files = write_export_files(latex_str, create_export_contents(latex_str, answer, mode))
    return latex_str, answer, hint, *files


def clear_drawing_state():
    return "", "No expression to solve.", "Clear the canvas or enter LaTeX, then try again.", None, None, None


# --- Gradio Interface (Member 2 UI Spec) ---
with gr.Blocks(title="Draw-to-Detect Math Tool") as demo:
    gr.Markdown("# Draw-to-Detect Math Tool")
    gr.Markdown("Draw numbers and math symbols (`0-9`, `+`, `-`, `×`, `÷`, `=`, `x`, `^`, `√`) on the canvas below. Choose a pen color from the drawing toolbar.")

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
                height=560,
            )
            mode_selector = gr.Radio(
                choices=["Solve", "Detect Only", "Give Hint"],
                value="Solve",
                label="AI Mode",
            )
            detect_btn = gr.Button("Detect & Process", variant="primary")

        with gr.Column(scale=1):
            latex_out = gr.Textbox(label="Detected LaTeX Expression (edit if needed)", interactive=True)
            latex_preview = gr.Markdown("_Formatted math preview will appear here._")
            gr.Markdown("OCR can be inaccurate with handwriting. Correct the LaTeX above, then solve it here. If the field is empty, this button reads the canvas.")
            solve_btn = gr.Button("Solve Expression")
            answer_out = gr.Textbox(label="Answer / Output", interactive=False)
            hint_state = gr.State("")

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

if __name__ == "__main__":
    demo.launch()
