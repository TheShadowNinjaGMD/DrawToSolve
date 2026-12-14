"""Fine-tune GLM-OCR on labeled math images."""

import argparse
import csv
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    EarlyStoppingCallback,
    GlmOcrForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

DEFAULT_MODEL_ID = "zai-org/GLM-OCR"


class GLMOcrMathDataset(Dataset[dict[str, Any]]):
    """Read image/LaTeX pairs and format them for GLM-OCR chat training."""

    def __init__(self, csv_path: Path, processor: Any, max_target_length: int) -> None:
        self.csv_path = csv_path
        self.processor = processor
        self.samples: list[tuple[Path, str]] = []

        with csv_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not {"image", "text"}.issubset(reader.fieldnames):
                raise ValueError(f"{csv_path} must have 'image' and 'text' columns")

            for row_number, row in enumerate(reader, start=2):
                image_name = (row.get("image") or "").strip()
                text = (row.get("text") or "").strip()
                if not image_name or not text:
                    raise ValueError(
                        f"{csv_path}:{row_number} must contain a non-empty image path and text"
                    )
                image_path = Path(image_name)
                if not image_path.is_absolute():
                    image_path = csv_path.parent / image_path
                if not image_path.is_file():
                    raise FileNotFoundError(f"{csv_path}:{row_number}: image not found: {image_path}")
                self.samples.append((image_path, text))

        if not self.samples:
            raise ValueError(f"{csv_path} contains no training examples")
        if max_target_length < 2:
            raise ValueError("--max-target-length must be at least 2")
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, text = self.samples[index]
        with Image.open(image_path) as image:
            pil_image = image.convert("RGB")

            prompt_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": "Formula Recognition:"},
                    ],
                }
            ]
            training_messages = prompt_messages + [
                {"role": "assistant", "content": [{"type": "text", "text": text}]}
            ]

            prompt = self.processor.apply_chat_template(
                prompt_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            full = self.processor.apply_chat_template(
                training_messages,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=True,
                return_tensors="pt",
            )

        input_ids = full["input_ids"].squeeze(0)
        prompt_length = min(prompt["input_ids"].shape[-1], input_ids.numel())
        input_ids = input_ids[:prompt_length + self.max_target_length]
        labels = input_ids.clone()
        labels[:prompt_length] = -100

        result: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": full["attention_mask"].squeeze(0)[:input_ids.numel()],
            "labels": labels,
        }
        if "mm_token_type_ids" in full:
            result["mm_token_type_ids"] = full["mm_token_type_ids"].squeeze(0)[
                :input_ids.numel()
            ]
        for key in ("pixel_values", "image_grid_thw"):
            if key in full:
                result[key] = full[key].squeeze(0)
        return result


class GLMOcrDataCollator:
    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        padded_inputs = self.processor.tokenizer.pad(
            {"input_ids": [example["input_ids"] for example in examples]},
            padding=True,
            return_tensors="pt",
        )
        input_ids = padded_inputs.input_ids
        attention_mask = padded_inputs.attention_mask
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("The model tokenizer must define a pad token")
        padding_side = self.processor.tokenizer.padding_side
        if padding_side not in {"left", "right"}:
            raise ValueError(f"Unsupported tokenizer padding side: {padding_side}")

        labels = torch.full_like(input_ids, -100)
        padding_offsets: list[int] = []
        for row, example in enumerate(examples):
            input_length = example["input_ids"].numel()
            if example["labels"].numel() != input_length:
                raise ValueError("labels must match the input_ids length")
            offset = input_ids.shape[1] - input_length if padding_side == "left" else 0
            padding_offsets.append(offset)
            example_labels = example["labels"]
            labels[row, offset : offset + input_length] = example_labels

        batch: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if any("mm_token_type_ids" in example for example in examples):
            if not all("mm_token_type_ids" in example for example in examples):
                raise ValueError("All examples must provide mm_token_type_ids")
            mm_token_type_ids = torch.zeros_like(input_ids)
            for row, (example, offset) in enumerate(zip(examples, padding_offsets)):
                token_type_ids = example["mm_token_type_ids"]
                if token_type_ids.numel() != example["input_ids"].numel():
                    raise ValueError("mm_token_type_ids must match the input_ids length")
                mm_token_type_ids[row, offset : offset + token_type_ids.numel()] = token_type_ids
            batch["mm_token_type_ids"] = mm_token_type_ids

        for key in ("pixel_values", "image_grid_thw"):
            values = [example[key] for example in examples if key in example]
            if values:
                batch[key] = (
                    torch.cat(values, dim=0) if key == "pixel_values" else torch.stack(values)
                )
        return batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune GLM-OCR to recognize handwritten math from labeled images."
    )
    parser.add_argument("--train-csv", type=Path, required=True, help="CSV with image,text columns")
    parser.add_argument(
        "--validation-csv",
        type=Path,
        required=True,
        help="Separate validation CSV with image,text columns",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/math-ocr"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--max-target-length",
        type=int,
        default=256,
        help="Maximum number of assistant response tokens (excluding the prompt)",
    )
    parser.add_argument("--patience", type=int, default=3, help="Stop after this many stale evals")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("--epochs and --batch-size must be positive")
    if args.gradient_accumulation_steps <= 0 or args.patience <= 0:
        raise ValueError("--gradient-accumulation-steps and --patience must be positive")
    if args.learning_rate <= 0 or args.num_workers < 0:
        raise ValueError("--learning-rate must be positive and --num-workers cannot be negative")
    if args.train_csv.resolve() == args.validation_csv.resolve():
        raise ValueError("Training and validation data must use separate CSV files")

    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = GlmOcrForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False
    train_dataset = GLMOcrMathDataset(args.train_csv, processor, args.max_target_length)
    validation_dataset = GLMOcrMathDataset(args.validation_csv, processor, args.max_target_length)
    data_collator = GLMOcrDataCollator(processor)
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="steps",
        logging_steps=25,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
        remove_unused_columns=False,
        activation_checkpointing=True,
        fp16=torch.cuda.is_available(),
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        processing_class=processor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    trainer.train()

    model.config.use_cache = True
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(args.output_dir)
    print(f"Best model and processor saved to {args.output_dir}")


if __name__ == "__main__":
    main()
