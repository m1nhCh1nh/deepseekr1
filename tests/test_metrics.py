from src.eval.metrics import (
    extract_answer, has_valid_format, gsm8k_equal, math_equal, clean_text,
    majority_answer, score_question,
)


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
