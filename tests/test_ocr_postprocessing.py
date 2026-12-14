import unittest
from unittest.mock import patch

import numpy as np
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


class RecognitionFallbackTests(unittest.TestCase):
    def test_preserves_model_recognized_superscript_latex(self):
        image = Image.new("RGB", (200, 120), "white")

        with patch.object(app, "_predict_math", return_value=r"9^{49}"):
            self.assertEqual(app.recognize_math(image), r"9^{49}")

    def test_corrects_square_root_misread_of_absolute_value_bars(self):
        image = Image.new("RGB", (400, 260), "white")
        draw = ImageDraw.Draw(image)
        draw.line((65, 35, 65, 210), fill="black", width=6)
        draw.line((335, 55, 335, 225), fill="black", width=6)
        draw.line((190, 110, 210, 135), fill="black", width=6)
        draw.line((210, 110, 190, 135), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value=r"\sqrt{x}"):
            self.assertEqual(app.recognize_math(image), "|x|")

    def test_does_not_convert_a_radical_to_absolute_value(self):
        image = Image.new("RGB", (400, 260), "white")
        draw = ImageDraw.Draw(image)
        draw.line((65, 120, 80, 155, 100, 55, 110, 70, 300, 70), fill="black", width=6)
        draw.line((190, 105, 210, 130), fill="black", width=6)
        draw.line((210, 105, 190, 130), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value=r"\sqrt{x}"):
            self.assertEqual(app.recognize_math(image), r"\sqrt{x}")

    def test_corrects_caret_misread_as_one_between_base_and_exponent(self):
        image = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(image)
        draw.line((55, 100, 55, 190), fill="black", width=6)
        draw.line((120, 150, 175, 70), fill="black", width=6)
        draw.line((175, 70, 180, 160), fill="black", width=6)
        draw.line((240, 105, 240, 175), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="919"):
            self.assertEqual(app.recognize_math(image), r"9^{9}")

    def test_corrects_caret_misread_as_decimal_point(self):
        image = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(image)
        draw.line((55, 100, 55, 190), fill="black", width=6)
        draw.line((120, 80, 150, 35), fill="black", width=6)
        draw.line((150, 35, 180, 80), fill="black", width=6)
        draw.line((240, 35, 240, 105), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="9.19"):
            self.assertEqual(app.recognize_math(image), r"9^{9}")

    def test_keeps_caret_and_exponent_separate_when_their_bounds_touch(self):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.line((50, 60, 130, 60, 95, 190), fill="black", width=7)
        draw.line((160, 180, 185, 120), fill="black", width=7)
        draw.line((185, 120, 210, 180), fill="black", width=7)
        draw.line((210, 90, 250, 90, 250, 110, 210, 155, 255, 155), fill="black", width=7)

        with patch.object(app, "_predict_math", return_value="7.12"):
            self.assertEqual(app.recognize_math(image), r"7^{2}")

    def test_removes_a_caret_misread_as_one_from_latex_exponent(self):
        image = Image.new("RGB", (400, 280), "white")
        draw = ImageDraw.Draw(image)
        draw.line((60, 50, 60, 230), fill="black", width=6)
        draw.line((155, 90, 175, 70, 175, 135), fill="black", width=6)
        draw.line((280, 70, 280, 190), fill="black", width=6)
        draw.line((250, 110, 310, 110), fill="black", width=6)
        draw.line((300, 70, 300, 190), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value=r"1^{14}"):
            self.assertEqual(app.recognize_math(image), r"1^{4}")

    def test_corrects_caret_misread_as_nine_in_flat_power(self):
        image = Image.new("RGB", (360, 300), "white")
        draw = ImageDraw.Draw(image)
        draw.line((60, 100, 130, 100, 100, 160, 60, 220, 140, 220), fill="black", width=6)
        draw.line((150, 230, 153, 185, 166, 178, 170, 205, 180, 255), fill="black", width=6)
        draw.line((250, 70, 250, 190), fill="black", width=6)
        draw.line((220, 110, 280, 110), fill="black", width=6)
        draw.line((270, 70, 270, 190), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="294"):
            self.assertEqual(app.recognize_math(image), r"2^{4}")

    def test_preserves_aligned_two_digit_exponent(self):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.line((50, 50, 50, 210), fill="black", width=6)
        draw.line((140, 70, 140, 140), fill="black", width=6)
        draw.line((220, 70, 220, 140), fill="black", width=6)
        draw.line((190, 100, 240, 100), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value=r"1^{14}"):
            self.assertEqual(app.recognize_math(image), r"1^{14}")

    def test_groups_disconnected_strokes_of_exponent_digit(self):
        image = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(image)
        draw.line((50, 80, 125, 80, 75, 130, 50, 180, 125, 180), fill="black", width=6)
        draw.line((150, 180, 180, 120), fill="black", width=6)
        draw.line((180, 120, 210, 180), fill="black", width=6)
        draw.line((240, 55, 275, 55, 275, 95), fill="black", width=6)
        draw.line((275, 110, 275, 175), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="214"):
            self.assertEqual(app.recognize_math(image), r"2^{4}")

    def test_does_not_convert_a_straight_one_to_a_caret(self):
        image = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(image)
        draw.line((55, 100, 55, 190), fill="black", width=6)
        draw.line((150, 100, 150, 170), fill="black", width=6)
        draw.line((240, 35, 240, 105), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="919"):
            self.assertEqual(app.recognize_math(image), "919")

    def test_solve_button_corrects_existing_flat_ocr_from_canvas(self):
        image = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(image)
        draw.line((50, 80, 125, 80, 75, 130, 50, 180, 125, 180), fill="black", width=6)
        draw.line((150, 180, 180, 120), fill="black", width=6)
        draw.line((180, 120, 210, 180), fill="black", width=6)
        draw.line((240, 55, 275, 55, 275, 95), fill="black", width=6)
        draw.line((275, 110, 275, 175), fill="black", width=6)

        latex, answer, *_ = app.solve_and_export("214", "Solve", np.asarray(image))

        self.assertEqual(latex, r"2^{4}")
        self.assertEqual(answer, "16")

    def test_recovers_one_plus_one_when_model_only_detects_plus(self):
        image = Image.new("RGB", (400, 200), "white")
        draw = ImageDraw.Draw(image)
        draw.line((90, 30, 90, 130), fill="black", width=6)
        draw.line((140, 90, 205, 90), fill="black", width=6)
        draw.line((172, 65, 172, 115), fill="black", width=6)
        draw.line((245, 30, 245, 130), fill="black", width=6)

        with patch.object(app, "_predict_math", return_value="+"):
            self.assertEqual(app.recognize_math(image), "1+1")

    def test_reads_stacked_zero_fraction_instead_of_percent(self):
        image = Image.new("RGB", (320, 260), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((130, 45, 190, 95), outline="black", width=6)
        draw.line((110, 120, 210, 120), fill="black", width=6)
        draw.ellipse((130, 145, 190, 195), outline="black", width=6)

        with patch.object(app, "_predict_math", return_value="%"):
            self.assertEqual(app.recognize_math(image), r"\frac{0}{0}")

    def test_keeps_a_diagonal_percent_sign_as_percent(self):
        image = Image.new("RGB", (320, 260), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((95, 35, 125, 65), outline="black", width=5)
        draw.line((100, 175, 220, 45), fill="black", width=5)
        draw.ellipse((195, 145, 225, 175), outline="black", width=5)

        with patch.object(app, "_predict_math", return_value="%"):
            self.assertEqual(app.recognize_math(image), "%")


class LatexPreviewTests(unittest.TestCase):
    def test_renders_incomplete_operator_as_raw_latex(self):
        self.assertEqual(app.render_latex_preview("+"), "$$\n+\n$$")

    def test_renders_sum_without_bounds_as_raw_latex(self):
        self.assertEqual(app.render_latex_preview(r"\sum 1"), "$$\n\\sum 1\n$$")

    def test_renders_parser_rejected_latex_without_a_reading_error(self):
        expression = r"\div^{1}/D"

        self.assertEqual(
            app.render_latex_preview(expression),
            "$$\n\\div^{1}/D\n$$",
        )


class SolveExpressionTests(unittest.TestCase):
    def test_float_answers_are_rounded_to_two_decimal_places(self):
        answer, _ = app.solve_latex_expression("7.120000000000000", "Solve")
        rounded_answer, _ = app.solve_latex_expression("7.126", "Solve")
        exact_fraction, _ = app.solve_latex_expression(r"\frac{1}{3}", "Solve")
        equation_answer, _ = app.solve_latex_expression("x=7.126", "Solve")

        self.assertEqual(answer, "7.12")
        self.assertEqual(rounded_answer, "7.13")
        self.assertEqual(exact_fraction, "1/3")
        self.assertEqual(equation_answer, "x = 7.13")

    def test_zero_over_zero_returns_undefined_instead_of_nan(self):
        for expression in (r"\frac{0}{0}", "0/0", r"\frac{\sqrt[3]{3}}{0}"):
            with self.subTest(expression=expression):
                answer, hint = app.solve_latex_expression(expression, "Solve")

                self.assertEqual(answer, "Undefined")
                self.assertIn("divides by zero", hint)

    def test_mixed_number_keeps_the_whole_number_when_solving(self):
        expression = r"1\frac{1}{7}"
        answer, _ = app.solve_latex_expression(expression, "Solve")

        self.assertEqual(app.format_latex_expression(expression), expression)
        self.assertEqual(answer, "8/7")

    def test_solves_limits_at_finite_values_and_infinity(self):
        finite_answer, _ = app.solve_latex_expression(
            r"\lim_{x\to 0} \frac{\sin x}{x}",
            "Solve",
        )
        infinite_answer, _ = app.solve_latex_expression(
            r"\lim_{x\to\infty} \frac{1}{x}",
            "Solve",
        )

        self.assertEqual(finite_answer, "1")
        self.assertEqual(infinite_answer, "0")

    def test_equation_with_undefined_side_returns_undefined(self):
        answer, _ = app.solve_latex_expression("0/0=1", "Solve")

        self.assertEqual(answer, "Undefined")

    def test_unsupported_latex_keeps_preview_without_a_reading_error(self):
        answer, hint = app.solve_latex_expression("+", "Solve")

        self.assertEqual(answer, "Expression displayed; no result.")
        self.assertIn("formatted preview is preserved", hint)
        _, plain_content, _ = app.create_export_contents("+", answer, "Solve")
        self.assertEqual(plain_content.strip(), "+")


if __name__ == "__main__":
    unittest.main()
