# A tool to convert your drawings to math.

Handwritten math recognition uses [TrOCR Math Handwritten](https://huggingface.co/fhswf/TrOCR_Math_handwritten), fine-tuned on the MathWriting dataset. The model runs locally and downloads about 2.44 GB of weights from Hugging Face on first launch. Its weights are licensed under AFL-3.0. Recognition can still make mistakes; review the detected LaTeX before solving.

Detected LaTeX is normalized automatically. Exports include a readable plain-text result and a Markdown code block; files are named with the equation and export time.
