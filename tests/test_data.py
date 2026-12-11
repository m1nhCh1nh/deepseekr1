import unittest
from src.rl.data import convert_row


class TestConvert(unittest.TestCase):
    def test_templated_prompt_kept_as_is(self):
        ex = {"prompt": "A conversation... User: 1+1?\nAssistant:", "answer": " 2 ", "completion": "<think>x</think>"}
        out = convert_row(ex, "prompt", "answer", None, True)
        self.assertEqual(out, {"prompt": ex["prompt"], "answer": "2"})
        self.assertNotIn("completion", out)  # E2 không được dùng lời giải của R1

    def test_raw_problem(self):
        out = convert_row({"problem": "1+1?", "answer": "2"}, "problem", "answer", None, False)
        self.assertEqual(out, {"problem": "1+1?", "answer": "2"})

    def test_answer_from_boxed_solution(self):
        out = convert_row({"problem": "q", "solution": "so \\boxed{\\frac{1}{2}}"}, "problem", None, "solution", False)
        self.assertEqual(out["answer"], "\\frac{1}{2}")


if __name__ == "__main__":
    unittest.main()
