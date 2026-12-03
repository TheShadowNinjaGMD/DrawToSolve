import tempfile
import gradio as gr
from PIL import Image
from pix2tex.cli import LatexOCR
import sympy as sp
from sympy.parsing.latex import parse_latex

# Load lightweight math OCR model once at startup (~25M parameters, runs on CPU)
ocr_model = LatexOCR()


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

    except Exception:
        return "Could not evaluate symbolically (check symbol clarity).", "Try writing numbers and operators (+, -, *, /, =) clearly with spacing."


def process_drawing(sketch_data, mode):
    """Main pipeline: Canvas -> LaTeX OCR -> Math Solver -> Export Files."""
    img = preprocess_canvas(sketch_data)
    if img is None:
        return "No drawing detected.", "Please draw on the canvas first.", "", None, None, None

    # 1. Detect math symbols as LaTeX
    detected_latex = ocr_model(img).strip()
    if not detected_latex:
        return "No symbols detected.", "Try drawing larger and clearer.", "", None, None, None

    # 2. Solve or generate rule-based hint
    answer, hint = solve_latex_expression(detected_latex, mode)

    # 3. Generate export files (.tex, .txt, .md)
    tex_content = (
        "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n"
        f"\\section*{{Detected Expression}}\n$${detected_latex}$$\n"
        f"\\section*{{Result}}\n{answer}\n"
        f"\\section*{{Hint}}\n{hint}\n"
        "\\end{document}\n"
    )
    txt_content = (
        f"DETECTED EXPRESSION: {detected_latex}\n"
        f"RESULT: {answer}\n"
        f"HINT: {hint}\n"
    )
    md_content = (
        f"## Detected Expression\n$${detected_latex}$$\n\n"
        f"## Result\n**{answer}**\n\n"
        f"## Hint\n{hint}\n"
    )

    tex_path = tempfile.NamedTemporaryFile(delete=False, suffix=".tex", mode="w", encoding="utf-8")
    tex_path.write(tex_content)
    tex_path.close()

    txt_path = tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="w", encoding="utf-8")
    txt_path.write(txt_content)
    txt_path.close()

    md_path = tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w", encoding="utf-8")
    md_path.write(md_content)
    md_path.close()

    return detected_latex, answer, hint, tex_path.name, txt_path.name, md_path.name


def handle_feedback(choice, current_hint):
    """Member 2's Yes/No comprehension feedback loop."""
    if choice == "Yes":
        return "Awesome! Clear the canvas whenever you're ready to draw another problem."
    return f"No problem! Step-by-step breakdown: {current_hint} Try breaking the expression into smaller parts first."


# --- Gradio Interface (Member 2 UI Spec) ---
with gr.Blocks(title="Draw-to-Detect Math Tool") as demo:
    gr.Markdown("# Draw-to-Detect Math Tool")
    gr.Markdown("Draw numbers and math symbols (`0-9`, `+`, `-`, `×`, `÷`, `=`, `x`, `^`, `√`) on the canvas below.")

    with gr.Row():
        with gr.Column(scale=1):
            canvas = gr.Sketchpad(
                label="Math Drawing Pad",
                type="numpy",
                brush=gr.Brush(default_size=4, colors=["#000000"], color_mode="fixed"),
                height=320,
            )
            mode_selector = gr.Radio(
                choices=["Solve", "Detect Only", "Give Hint"],
                value="Solve",
                label="AI Mode",
            )
            detect_btn = gr.Button("Detect & Process", variant="primary")

        with gr.Column(scale=1):
            latex_out = gr.Textbox(label="Detected LaTeX Expression", interactive=False)
            answer_out = gr.Textbox(label="Answer / Output", interactive=False)
            hint_state = gr.State("")

            gr.Markdown("### Export Result")
            with gr.Row():
                tex_file = gr.File(label="LaTeX (.tex)")
                txt_file = gr.File(label="Plain Text (.txt)")
                md_file = gr.File(label="Markdown (.md)")

            gr.Markdown("### Did you understand?")
            with gr.Row():
                yes_btn = gr.Button("Yes")
                no_btn = gr.Button("No")
            feedback_out = gr.Textbox(label="Feedback Response", interactive=False)

    detect_btn.click(
        fn=process_drawing,
        inputs=[canvas, mode_selector],
        outputs=[latex_out, answer_out, hint_state, tex_file, txt_file, md_file],
    )
    yes_btn.click(fn=lambda h: handle_feedback("Yes", h), inputs=[hint_state], outputs=[feedback_out])
    no_btn.click(fn=lambda h: handle_feedback("No", h), inputs=[hint_state], outputs=[feedback_out])

if __name__ == "__main__":
    print("Buy me a coffee. Donate at scam.com")
    demo.launch()
