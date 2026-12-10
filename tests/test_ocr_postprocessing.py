import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw
import transformers


class _StubModel:
    def to(self, device):
        return self

    def eval(self):
        return self


with (
    patch.object(transformers.AutoProcessor, "from_pretrained", return_value=object()),
    patch.object(
        transformers.GlmOcrForConditionalGeneration,
        "from_pretrained",
        return_value=_StubModel(),
    ),
):
    import app


class SpuriousDigitRelationTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (400, 200), "white")
        self.draw = ImageDraw.Draw(self.image)

    def test_removes_relation_between_two_adjacent_digit_marks(self):
        self.draw.line(
            [
                (55, 145), (55, 85), (70, 65), (95, 65), (110, 80),
                (110, 130), (95, 145), (70, 145), (55, 130),
            ],
            fill="black",
            width=6,
        )
        self.draw.line([(130, 65), (185, 65), (155, 145)], fill="black", width=6)

        self.assertEqual(
            app._correct_spurious_digit_relation(self.image, r"6\sim 7"),
            "67",
        )

    def test_keeps_relation_when_it_is_a_separate_mark(self):
        self.draw.line(
            [
                (55, 145), (55, 85), (70, 65), (95, 65), (110, 80),
                (110, 130), (95, 145), (70, 145), (55, 130),
            ],
            fill="black",
            width=6,
        )
        self.draw.line(
            [(140, 95), (150, 85), (160, 105), (170, 85), (180, 105), (190, 95)],
            fill="black",
            width=6,
        )
        self.draw.line([(220, 65), (275, 65), (245, 145)], fill="black", width=6)

        self.assertEqual(
            app._correct_spurious_digit_relation(self.image, r"6\sim 7"),
            r"6\sim 7",
        )


if __name__ == "__main__":
    unittest.main()
