import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from train import GLMOcrMathDataset


class _StubProcessor:
    def apply_chat_template(self, messages, **kwargs):
        has_assistant = any(message["role"] == "assistant" for message in messages)
        tokens = [1, 2, 3, 4, 10, 11, 12] if has_assistant else [1, 2, 3, 4]
        return {
            "input_ids": torch.tensor([tokens]),
            "attention_mask": torch.ones((1, len(tokens)), dtype=torch.long),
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


if __name__ == "__main__":
    unittest.main()
