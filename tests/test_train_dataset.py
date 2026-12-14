import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from train import GLMOcrDataCollator, GLMOcrMathDataset


class _StubTokenizer:
    pad_token_id = 0
    padding_side = "left"

    def pad(self, inputs, **kwargs):
        input_ids = inputs["input_ids"]
        max_length = max(sequence.numel() for sequence in input_ids)
        padded_input_ids = []
        attention_masks = []
        for sequence in input_ids:
            padding_length = max_length - sequence.numel()
            if self.padding_side == "left":
                padded_input_ids.append(
                    torch.nn.functional.pad(sequence, (padding_length, 0), value=self.pad_token_id)
                )
                attention_masks.append(
                    torch.nn.functional.pad(torch.ones_like(sequence), (padding_length, 0))
                )
            else:
                padded_input_ids.append(
                    torch.nn.functional.pad(sequence, (0, padding_length), value=self.pad_token_id)
                )
                attention_masks.append(
                    torch.nn.functional.pad(torch.ones_like(sequence), (0, padding_length))
                )
        return SimpleNamespace(
            input_ids=torch.stack(padded_input_ids),
            attention_mask=torch.stack(attention_masks),
        )


class _StubProcessor:
    def __init__(self):
        self.tokenizer = _StubTokenizer()

    def apply_chat_template(self, messages, **kwargs):
        has_assistant = any(message["role"] == "assistant" for message in messages)
        tokens = [1, 2, 3, 4, 10, 11, 12] if has_assistant else [1, 2, 3, 4]
        return {
            "input_ids": torch.tensor([tokens]),
            "attention_mask": torch.ones((1, len(tokens)), dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 0, 1, 1, 0, 1, 1][: len(tokens)]]),
        }


class GLMOcrMathDatasetTests(unittest.TestCase):
    def test_target_length_does_not_truncate_prompt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            image_path = data_dir / "sample.png"
            Image.new("RGB", (8, 8), "white").save(image_path)
            csv_path = data_dir / "samples.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["image", "text"])
                writer.writerow(["sample.png", "x"])

            dataset = GLMOcrMathDataset(csv_path, _StubProcessor(), max_target_length=2)
            example = dataset[0]

        self.assertEqual(example["input_ids"].tolist(), [1, 2, 3, 4, 10, 11])
        self.assertEqual(example["labels"].tolist(), [-100, -100, -100, -100, 10, 11])
        self.assertEqual(example["attention_mask"].tolist(), [1, 1, 1, 1, 1, 1])
        self.assertEqual(example["mm_token_type_ids"].tolist(), [0, 0, 1, 1, 0, 1])

    def test_collator_concatenates_variable_sized_image_patches(self):
        collator = GLMOcrDataCollator(_StubProcessor())
        first_pixels = torch.tensor([[1, 2], [3, 4]])
        second_pixels = torch.tensor([[5, 6], [7, 8], [9, 10]])
        examples = [
            {
                "input_ids": torch.tensor([1, 2]),
                "labels": torch.tensor([-100, 2]),
                "mm_token_type_ids": torch.tensor([0, 1]),
                "pixel_values": first_pixels,
                "image_grid_thw": torch.tensor([1, 2, 2]),
            },
            {
                "input_ids": torch.tensor([1, 3, 4]),
                "labels": torch.tensor([-100, 3, 4]),
                "mm_token_type_ids": torch.tensor([0, 1, 1]),
                "pixel_values": second_pixels,
                "image_grid_thw": torch.tensor([1, 2, 3]),
            },
        ]

        batch = collator(examples)

        self.assertTrue(torch.equal(batch["pixel_values"], torch.cat([first_pixels, second_pixels])))
        self.assertEqual(batch["image_grid_thw"].tolist(), [[1, 2, 2], [1, 2, 3]])
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2], [1, 3, 4]])
        self.assertEqual(batch["attention_mask"].tolist(), [[0, 1, 1], [1, 1, 1]])
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 2], [-100, 3, 4]])
        self.assertEqual(batch["mm_token_type_ids"].tolist(), [[0, 0, 1], [0, 1, 1]])


if __name__ == "__main__":
    unittest.main()
