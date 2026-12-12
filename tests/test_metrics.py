from src.eval.metrics import (
    extract_answer, has_valid_format, gsm8k_equal, math_equal, clean_text,
    majority_answer, score_question,
)
from src.eval.analyze import rescore


def test_extract_answer_tag():
    assert extract_answer("<think>work</think><answer>42</answer>") == "42"


def test_extract_boxed():
    assert extract_answer(r"Answer is \boxed{42}") == "42"


def test_gsm8k_equal():
    assert gsm8k_equal("The answer is 42", "42")
    assert gsm8k_equal("<answer>$1,000</answer>", "1000")


def test_format():
    assert has_valid_format("<think>x</think><answer>1</answer>")
    assert not has_valid_format("<answer>1</answer><think>x</think>")
    assert has_valid_format(r"<think>x</think>\boxed{\frac{1}{2}}", "boxed")
    assert not has_valid_format(r"<think>x</think>\boxed{}", "boxed")
    assert not has_valid_format(r"<think>x</think>\boxed{1}", "tags")


def test_rescore_uses_prompt_format():
    row = {
        "predictions": [r"<think>work</think>\boxed{42}"],
        "finished": [True],
        "gold_answer": "42",
        "dataset": "gsm8k",
        "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "gen_tokens": [4],
        "prompt_id": "r1_boxed",
    }
    assert rescore(row)["format"] == 1.0
    row["prompt_id"] = "table1"
    assert rescore(row)["format"] == 0.0


def test_math_equal_simple():
    assert math_equal(r"\boxed{3}", "3")


def test_math_equal_latex_variants():
    assert math_equal(r"\boxed{\dfrac{14}{3}}", r"\frac{14}{3}")
    assert math_equal(r"\boxed{(3, \frac{\pi}{2})}", r"\left( 3, \frac{\pi}{2} \right)")
    assert math_equal(r"\boxed{p-q}", "p - q")
    assert not math_equal(r"\boxed{4}", "3")


def test_clean_text_cuts_padding():
    s = "abc<|endoftext|><|endoftext|><|endoftext|>"
    assert clean_text(s) == "abc"
    assert clean_text("x<｜end▁of▁sentence｜>junk") == "x"


def test_old_r1_garbage_is_wrong():
    # Lỗi cũ: mô hình chỉ in '</answer><EOS>' -> phải bị chấm sai, không có đáp án.
    assert extract_answer("</answer><｜end▁of▁sentence｜>") == "</answer>"
    assert not gsm8k_equal("</answer><｜end▁of▁sentence｜>", "18")


def test_unfinished_think_has_no_answer():
    s = "<think>\nLet me compute 16-3-4 = 9 so"          # bị cắt giữa chừng
    assert extract_answer(s) == ""
    assert not math_equal(s, "9")


def test_r1_after_think_boxed():
    s = "<think>\nreasoning 7\n</think>\nThe result is \\boxed{18}."
    assert extract_answer(s) == "18"


def test_majority_normalizes_numbers():
    preds = ["<answer>$18</answer>", "<answer>18</answer>", "<answer>20</answer>"]
    assert majority_answer(preds, "gsm8k") in ("$18", "18")


def test_score_question_truncation_and_no_answer():
    preds = ["<think>a</think><answer>5</answer>", "<think>cut off"]
    m = score_question(preds, "5", "gsm8k", finished=[True, False])
    assert m["pass@1"] == 0.5
    assert m["truncation_rate"] == 0.5
    assert m["no_answer_rate"] == 0.5
    assert m["cons@k"]["1"] == 1.0


def test_finished_sample_with_unclosed_think_still_has_answer():
    # Tự kết thúc nhưng quên đóng </think>: vẫn trích đáp án. Bị cắt (hoặc không rõ): không có đáp án.
    s = "<think>\nwork\nThe total is \\boxed{48}."
    assert extract_answer(s) == "" and extract_answer(s, False) == ""
    assert extract_answer(s, True) == "48"
    assert gsm8k_equal(s, "48", True) and not gsm8k_equal(s, "48", False)


def test_think_closed_with_answer_tag_by_mistake():
    # R1 hay đóng phần suy luận bằng </answer>; thẻ lạc không được trở thành "đáp án".
    s = "<think>\nTotal = 2 bolts + 1 bolt = 3 bolts\n\nTherefore, the robe takes a total of 3 bolts of fiber.\n</answer>"
    assert extract_answer(s, True) == "Therefore, the robe takes a total of 3 bolts of fiber."
    assert gsm8k_equal(s, "3", True)
    assert extract_answer("<think>\n</answer>", True) == ""


def test_score_question_uses_finished_flag():
    preds = ["<think>x \\boxed{5}", "<think>x \\boxed{5}"]
    m = score_question(preds, "5", "gsm8k", finished=[True, False])
    assert m["sample_correctness"] == [True, False]
    assert m["no_answer_rate"] == 0.5 and m["cons@k"]["1"] == 1.0
