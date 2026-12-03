from datetime import datetime
from pathlib import Path
import re
import tempfile
import gradio as gr
from PIL import Image
import sympy as sp
import torch
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

OCR_MODEL_ID = "fhswf/TrOCR_Math_handwritten"
ocr_processor = TrOCRProcessor.from_pretrained(OCR_MODEL_ID)
device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
model_dtype = torch.float16 if device.type in {"mps", "cuda"} else torch.float32
ocr_model = VisionEncoderDecoderModel.from_pretrained(
    OCR_MODEL_ID,
    torch_dtype=model_dtype,
).to(device).eval()

# Rebuild the model's deterministic positions if Transformers left them on the meta device.
position_embeddings = ocr_model.decoder.model.decoder.embed_positions
position_embeddings.weights = position_embeddings.get_embedding(
    position_embeddings.weights.shape[0],
    position_embeddings.embedding_dim,
    position_embeddings.padding_idx,
).to(device=device, dtype=model_dtype)


def recognize_math(image: Image.Image) -> str:
    pixel_values = ocr_processor(images=image, return_tensors="pt").pixel_values.to(device)
    with torch.inference_mode():
        generated = ocr_model.generate(pixel_values)
    return ocr_processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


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
    return composited


def solve_latex_expression(latex_str: str, mode: str):
    """Uses SymPy + rule-based logic to evaluate or give hints on detected LaTeX."""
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
        return f"{sp.latex(lhs)} = {sp.latex(rhs)}"

    try:
        return sp.latex(parse_latex(latex_str))
    except LaTeXParsingError:
        return latex_str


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


def solve_and_export(latex_str: str, mode: str):
    latex_str = format_latex_expression(latex_str)
    answer, hint = solve_latex_expression(latex_str, mode)
    files = write_export_files(latex_str, create_export_contents(latex_str, answer, mode))
    return latex_str, answer, hint, *files


# --- Gradio Interface (Member 2 UI Spec) ---
with gr.Blocks(title="Draw-to-Detect Math Tool") as demo:
    gr.Markdown("# Draw-to-Detect Math Tool")
    gr.Markdown("Draw numbers and math symbols (`0-9`, `+`, `-`, `×`, `÷`, `=`, `x`, `^`, `√`) on the canvas below.")

    with gr.Row():
        with gr.Column(scale=2):
            canvas = gr.Sketchpad(
                label="Math Drawing Pad",
                type="numpy",
                brush=gr.Brush(default_size=4, colors=["#000000"], color_mode="fixed"),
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
            gr.Markdown("OCR can be inaccurate with handwriting. Correct the LaTeX above, then solve it here.")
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
        inputs=[latex_out, mode_selector],
        outputs=[latex_out, answer_out, hint_state, tex_file, txt_file, md_file],
    )

if __name__ == "__main__":
    demo.launch()
