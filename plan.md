# Task: Draw-to-Detect Math Tool (Numbers, Symbols & Multi-Format Export)

## What It Does

* **Number & Math Symbol Detection:** Recognises hand-drawn digits (`0–9`), operators (`+`, `-`, `×`, `÷`, `=`), and algebra symbols (`x`, `y`, `^`, `√`) drawn on a digital canvas.
* **Lightweight Math & Rule Engine:** Uses deterministic math parsing (e.g., `SymPy`) and logic rules to evaluate expressions and generate step-by-step hints—no heavy LLM required.
* **Multi-Format Export:** Converts detected equations and solutions into copy-ready or downloadable **LaTeX (`.tex`)**, **Plain Text (`.txt`)**, or **Markdown (`.md`)** formats.

## How It Uses Math & Logic

* **Image & Coordinate Math:** Normalises stroke bounding boxes, scales pixel grids, and segments individual digits and symbols from left to right.
* **Symbol & Syntax Mapping:** Classifies stroke patterns into numeric values and operators, mapping spatial layouts (such as superscripts and fractions) into structured math syntax.
* **Symbolic Math & Logic Trees:** Uses `if/else` routing and symbolic math functions to solve equations and populate the chosen export template instantly.

### Example Logic

```text
canvas_image = capture_drawing()
expression = detect_math_symbols(canvas_image)  # e.g., detects "x^2 + 2x = 8"

if expression is empty then
    return "No numbers or symbols detected. Please draw clearly."
else
    result = solve_math(expression)  # Deterministic math/SymPy evaluation
    return format_output(expression, result, export_type)  # LaTeX, TXT, or MD
```

## Problem It Solves

* **Frictionless Math Digitisation:** Lets users hand-write equations naturally and export them into clean LaTeX, Markdown, or plain text without typing complex syntax.
* **Ultra-Fast & Lightweight:** Runs instantly offline on any device with minimal CPU/RAM usage and zero large model downloads.

## Planned Milestones & Tasks

### Member 2: Content & Interface Designer

* **Math Canvas & Export UI:** Build a clean interface with a drawing pad, **Clear** and **Detect** buttons, an output preview box, and **Export** buttons (`LaTeX`, `TXT`, `MD`).
* **Export & Response Templates:** Design clean templates so exported `.tex`, `.txt`, and `.md` files neatly separate the **Detected Expression**, **Answer**, and **Hint/Steps**.
* **Feedback Loop:** Add a comprehension check (e.g., *"Did you understand?"* with `Yes` / `No` buttons) that reveals a simpler rule-based hint if `No` is clicked.
* **Mode Toggles:** Provide simple modes for **Detect Only**, **Solve**, and **Give Hint**.

### Development Support

* **Digit & Symbol Recognition:** Integrate a lightweight math OCR/classifier (e.g., `pix2tex` for direct LaTeX OCR or a lightweight digit/symbol CNN) to convert drawn strokes into structured math strings.
* **Math Solver & Exporter:** Connect the parsed expression to a Python math parser (`SymPy`) and build file-export handlers for `.tex`, `.txt`, and `.md` downloads.

## Timeline

* **Lesson 1:** Canvas UI + handwritten digit and math symbol detection prototype
* **Lesson 2:** Connect detected math strings to the solver, add `Yes`/`No` feedback buttons, and build `LaTeX`/`TXT`/`MD` export functions
* **Lesson 3:** Test recognition accuracy across messy handwriting, operators (`+`, `-`, `×`, `÷`, `=`, `^`, `√`), and exported file formatting
