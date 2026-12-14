# DrawToSolve

<!-- badges:begin -->

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Top language](https://img.shields.io/github/languages/top/TheShadowNinjaGMD/DrawToSolve)
[![Stars](https://img.shields.io/github/stars/TheShadowNinjaGMD/DrawToSolve?style=flat)](https://github.com/TheShadowNinjaGMD/DrawToSolve/stargazers)

<!-- badges:end -->

> A tool to convert your drawings to math.

## Overview

Handwritten math recognition uses [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR), a 0.9B-parameter multimodal OCR model. Formula recognition is prompted directly from the drawn image. The model runs locally and downloads its weights from Hugging Face on first launch. GLM-OCR is released under the MIT license. Recognition can still make mistakes; review the detected LaTeX before solving.

Detected LaTeX is normalized automatically. Exports include a readable plain-text result and a Markdown code block; files are named with the equation and export time.
Floating-point answers are rounded to two decimal places; exact fractions remain exact.

Use the **Test OCR** panel to compare a drawing with expected LaTeX without solving it. The recognizer handles limits (for example, `\lim_{x\to 0} \frac{\sin x}{x}`), superscripts (`^{...}`; for example, `9^{49}`), subscripts (`_{...}`), common OCR confusions such as `|`/`1` and `z`/`2`, accidental `\sim` insertions between adjacent digits, and stacked `0/0` fractions mistaken for `%`. Mixed numbers are preserved when preparing expressions for solving. Handwriting recognition is not guaranteed to be perfect; review the editable LaTeX before solving. Select **Shape** eraser behavior, then use the canvas eraser to remove an entire connected mark by touching it. The draw tool remains selected until you manually choose another toolbar tool.

## Fine-tuning the OCR model

To fine-tune the pretrained GLM-OCR model, prepare separate `train.csv` and `validation.csv` files. Each CSV needs `image` and `text` columns; image paths are relative to that CSV's directory (or can be absolute). The `text` column should contain the exact LaTeX transcription.

```csv
image,text
images/example.png,\frac{1}{2}
```

Then run:

```bash
python train.py \
  --train-csv data/train.csv \
  --validation-csv data/validation.csv \
  --output-dir models/math-ocr
```

The script selects the best checkpoint using validation loss and saves the model and processor in `models/math-ocr`. To use it in the app, change `OCR_MODEL_ID` in `app.py` to that directory. Use a held-out validation set with examples representative of the handwriting you want to recognize.

This is **supervised fine-tuning**, not positive reinforcement learning. For each training PNG, `train.py` uses the paired LaTeX as the expected assistant response and updates the pretrained model to reduce token-prediction loss on that response. The prompt is excluded from the loss, and `--max-target-length` limits response tokens (not the prompt). Validation examples measure validation loss and help choose a checkpoint; they do not supply reward points or penalties. At inference, GLM-OCR generates LaTeX from the input image directly rather than looking up a visually similar training image.

### Collecting handwritten samples

Run the sample collector to open a local drawing page:

```bash
python trainsim.py
```

Draw a symbol or expression, enter its exact LaTeX label (for example `\times` or `\frac{1}{2}`), and choose whether it belongs in training or validation. The collector saves cropped, optimized 1-bit PNGs and compatible CSV files under `data/handwritten/`. Use those files directly with the fine-tuning command:

```bash
python train.py \
  --train-csv data/handwritten/train.csv \
  --validation-csv data/handwritten/validation.csv \
  --output-dir models/math-ocr
```

## Tech Stack

- Python

## Installation

```bash
git clone https://github.com/TheShadowNinjaGMD/DrawToSolve.git
cd DrawToSolve
```

For authenticated Hugging Face downloads, copy `.env.example` to `.env`, add your token as `HF_TOKEN`, then start the app with:

```bash
uv run --env-file .env app.py
```

`.env` is ignored by Git; keep your token there and do not commit it.

The app starts with Gradio sharing enabled and prints a public link. Anyone with that link can use the app while it is running; avoid entering private or sensitive drawings.

## Contributing

Issues and pull requests are welcome. For larger changes, please open an issue first to discuss what you would like to change.

<!-- license:begin -->

## License

Released under the [MIT License](LICENSE).

<!-- license:end -->

<!-- more-projects:begin -->

## Check Out My Other Projects

| Project                                                                  | Type       |
| ------------------------------------------------------------------------ | ---------- |
| [SwiftNote](https://github.com/TheShadowNinjaGMD/SwiftNote)               | macOS app  |
| [Timely.app](https://github.com/TheShadowNinjaGMD/Timely.app)             | Web app    |
| [cobra-chess](https://github.com/TheShadowNinjaGMD/cobra-chess)           | Chess tool |
| [Focus-Shade](https://github.com/TheShadowNinjaGMD/Focus-Shade)           | macOS app  |
| [remindersmenubar](https://github.com/TheShadowNinjaGMD/remindersmenubar) | macOS app  |
| [All projects](https://theshadowninjagmd.github.io/)                      | Portfolio  |

<!-- more-projects:end -->
