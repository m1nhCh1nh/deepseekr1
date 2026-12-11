import unittest
from unittest import mock

import src.rl.answer_utils as au
from src.rl.answer_utils import (HAS_MATH_VERIFY, _normalize, answers_match, extract_answer,
                                 last_boxed)
from src.rl.rewards import (accuracy_reward, format_ok, format_reward, make_reward_funcs,
                            reflection_count)

GOOD = "<think> 2+2 is 4 </think>\n<answer> 4 </answer>"


class TestExtract(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_answer(GOOD), "4")

    def test_boxed_nested(self):
        s = "<think>x</think><answer>\\boxed{\\frac{1}{2}}</answer>"
        self.assertEqual(extract_answer(s), "\\frac{1}{2}")

    def test_no_tag_or_truncated(self):
        self.assertIsNone(extract_answer("the answer is 4"))
        self.assertIsNone(extract_answer("<think>x</think><answer>4"))

    def test_empty_answer(self):
        self.assertIsNone(extract_answer("<think>x</think><answer>  </answer>"))

    def test_last_boxed_unclosed(self):
        self.assertIsNone(last_boxed("\\boxed{1"))

    def test_last_boxed_ignores_invalid_marker(self):
        self.assertIsNone(last_boxed(r"\boxednot 1 {x}"))
        self.assertEqual(last_boxed(r"\boxednot 1 {x} \boxed {y}"), "y")

    def test_last_boxed_nested_with_whitespace(self):
        self.assertEqual(last_boxed(r"\boxed  {a{b}c}"), "a{b}c")


class TestNormalize(unittest.TestCase):
    def test_idempotent(self):
        for s in ["\\left(-\\infty,-\\frac 12\\right)", "12 \\text{ gm}", "\\begin{pmatrix} 2/5 \\\\ -1/5 \\end{pmatrix}",
                  "50\\%", "x^{2} + 1", "\\text{(C)}", "1{,}000", "\\$5.00", "y = -\\frac{1}{2} x^2"]:
            once = _normalize(s)
            self.assertEqual(_normalize(once), once, s)

    def test_matrix_row_separator_kept(self):
        self.assertIn("\\\\", _normalize("\\begin{pmatrix} 1 \\\\ 2 \\end{pmatrix}"))


# Mỗi cặp (đáp án mô hình, đáp án chuẩn) phải ĐÚNG mà KHÔNG cần math-verify
SAME = [
    ("4", "4"), ("$18$", "18"), ("5.", "5"), ("1,000", "1000"), ("1{,}000", "1000"), ("5.0", "5"), (".5", "0.5"),
    ("0.5", "1/2"), ("\\dfrac{1}{2}", "\\frac{1}{2}"), ("\\tfrac{1}{2}", "\\frac 12"),
    ("\\frac 35", "\\dfrac{3}{5}"), ("\\frac {1} {2}", "\\frac{1}{2}"),
    ("0.0011", "0.0011_{2}"), ("664", "664_7"), ("1011", "1011_2"),
    ("x - 1", "x-1"), ("x + 1", "x+1"), ("(1, 2)", "(1,2)"), ("\\left( 1 \\right)", "(1)"),
    ("\\left(-\\infty,-\\frac 12\\right)\\cup \\left(-\\frac 12,\\infty\\right)",
     "(-\\infty, -\\frac{1}{2}) \\cup (-\\frac{1}{2}, \\infty)"),
    ("2 \\sqrt{3}", "2\\sqrt{3}"), ("3 \\pi", "3\\pi"), ("2 x", "2x"), ("\\sqrt 2", "\\sqrt{2}"),
    ("x^{2}", "x^2"), ("y = -\\frac{1}{2} x^2 + 4x - 6", "y = -\\frac{1}{2}x^2 + 4x - 6"),
    ("12", "12 \\text{ gm}"), ("312", "312 \\text{ dollars}"), ("100", "100\\text{ square units}"),
    ("7", "7 \\text{ days}"), ("840", "840\\text{ square inches}"), ("10", "10\\text{ cm}^2"),
    ("5\\sqrt{2}", "5\\sqrt{2}\\text{ cm}"),
    ("90\\%", "0.9"), ("78\\%", "0.78"), ("50%", "0.5"), ("0.5", "50\\%"),
    ("\\tan 15", "\\tan 15^\\circ"), ("30", "30^{\\circ}"), ("5", "\\$5"), ("1000", "\\$1{,}000"),
    ("\\text{odd}", "odd"), ("Odd", "\\text{odd}"), ("C", "\\text{(C)}"), ("(C)", "C"), ("\\textbf{(B)}", "B"),
    ("x=5", "5"), ("5", "x = 5"),
    ("\\begin{pmatrix} 2/5 \\\\ -1/5 \\end{pmatrix}", "\\begin{pmatrix} \\dfrac{2}{5} \\\\ -\\dfrac{1}{5} \\end{pmatrix}"),
]

# Mỗi cặp phải SAI
DIFFERENT = [
    ("4", "5"), ("a b", "ab"), ("1 2", "12"), ("50", "0.5"), ("50%", "0.05"), ("5%", "0.5"),
    ("50%", "50"), ("78\\%", "78"),
    ("1.2", "1.2_2"), ("664_7", "6647"), ("1011_2", "10112"),
    ("\\frac{1}{2}", "\\frac{1}{3}"), ("1/2", "1/3"), ("12", "21"), ("2x", "3x"), ("\\text{odd}", "\\text{even}"),
    ("C", "D"), ("x=5", "6"), ("(1,2)", "(2,1)"), ("", "4"), ("4", ""),
]


class TestMatch(unittest.TestCase):
    def test_same(self):
        for pred, gold in SAME:
            with self.subTest(pred=pred, gold=gold):
                self.assertTrue(answers_match(pred, gold))

    def test_different(self):
        for pred, gold in DIFFERENT:
            with self.subTest(pred=pred, gold=gold):
                self.assertFalse(answers_match(pred, gold))

    def test_none(self):
        self.assertFalse(answers_match(None, "4"))
        self.assertFalse(answers_match("4", None))

    # --- mô phỏng nhánh math-verify (chạy được cả khi chưa cài thư viện) ---
    def test_verifier_called_for_hard_cases(self):
        with mock.patch.object(au, "HAS_MATH_VERIFY", True), \
                mock.patch.object(au, "_mv_equal", return_value=True) as m:
            self.assertTrue(answers_match("\\sqrt{4}", "2"))
            m.assert_called_once()

    def test_verifier_allows_spaced_latex_function_arguments(self):
        with mock.patch.object(au, "HAS_MATH_VERIFY", True), \
                mock.patch.object(au, "_mv_equal", return_value=True) as m:
            self.assertTrue(answers_match(r"2 \sin b \cos a", r"2 \cos a \sin b"))
            m.assert_called_once()

    def test_verifier_not_called_when_ambiguous_gap_or_letters(self):
        with mock.patch.object(au, "HAS_MATH_VERIFY", True), \
                mock.patch.object(au, "_mv_equal", return_value=True) as m:
            self.assertFalse(answers_match("a b", "ab"))    # chữ với chữ: xử lý trước verifier
            self.assertFalse(answers_match("1 2", "12"))    # khoảng trắng giữa hai chữ số bị chặn
            m.assert_not_called()

    @unittest.skipUnless(HAS_MATH_VERIFY, "cần math-verify")
    def test_real_verifier(self):
        for a, b in [
            ("\\frac{1}{2}", "0.5"),
            ("\\frac{2}{4}", "\\frac{1}{2}"),
            ("\\sqrt{4}", "2"),
            (r"2 \sin b \cos a", r"2 \cos a \sin b"),
        ]:
            self.assertTrue(answers_match(a, b), (a, b))
        self.assertFalse(answers_match("a b", "ab"))
        self.assertFalse(answers_match("\\frac{1}{2}", "\\frac{1}{3}"))


class TestFormat(unittest.TestCase):
    def test_ok(self):
        self.assertTrue(format_ok(GOOD))
        self.assertTrue(format_ok("  " + GOOD + "\n"))
        self.assertTrue(format_ok(" <think>\nx\n</think>\n<answer>\n\\boxed{4}\n</answer>"))  # dạng completion của dataset

    def test_wrong_order(self):
        self.assertFalse(format_ok("<answer>4</answer><think>x</think>"))

    def test_missing_or_empty(self):
        self.assertFalse(format_ok("<think>x</think>"))
        self.assertFalse(format_ok("<think></think><answer>4</answer>"))
        self.assertFalse(format_ok("<think>x</think><answer> </answer>"))

    def test_duplicate_tags(self):
        self.assertFalse(format_ok(GOOD + "<think>y</think><answer>5</answer>"))

    def test_text_before_think(self):
        self.assertFalse(format_ok("Sure! " + GOOD))

    def test_trailing_text(self):
        t = GOOD + "\nUser: next question"
        self.assertTrue(format_ok(t, strict_end=False))
        self.assertFalse(format_ok(t, strict_end=True))


class TestRewardFuncs(unittest.TestCase):
    def test_accuracy_batch(self):
        comps = [GOOD, "<think>x</think><answer>5</answer>", "no tags 4"]
        self.assertEqual(accuracy_reward([""] * 3, comps, answer=["4", "4", "4"]), [1.0, 0.0, 0.0])

    def test_accuracy_uses_percentage_value(self):
        comps = ["<think>x</think><answer>\\boxed{78\\%}</answer>"]
        self.assertEqual(accuracy_reward([""], comps, answer=["0.78"]), [1.0])
        unmarked = ["<think>x</think><answer>\\boxed{78}</answer>"]
        self.assertEqual(accuracy_reward([""], unmarked, answer=["78\\%"]), [0.0])

    def test_accuracy_batch_length_mismatch(self):
        for completions, answers in (([GOOD], []), ([], ["4"])):
            with self.subTest(completions=len(completions), answers=len(answers)):
                with self.assertRaisesRegex(ValueError, "same length"):
                    accuracy_reward([""], completions, answer=answers)

    def test_chat_style_completion(self):
        comps = [[{"role": "assistant", "content": GOOD}]]
        self.assertEqual(accuracy_reward([""], comps, answer=["4"]), [1.0])
        self.assertEqual(format_reward([""], comps), [1.0])

    def test_reflection(self):
        c = ["Wait, let me check. Hmm, but that is wrong.", "plain"]
        self.assertEqual(reflection_count([""] * 2, c), [5.0, 0.0])

    def test_weights(self):
        f, w = make_reward_funcs(True)
        self.assertEqual(w, [1.0, 1.0, 0.0])
        f, w = make_reward_funcs(False)
        self.assertEqual(w, [1.0, 0.0, 0.0])
        self.assertEqual([x.__name__ for x in f], ["accuracy_reward", "format_reward", "reflection_count"])


if __name__ == "__main__":
    unittest.main()