"""Prompt chung cho mô hình nền, GRPO (E2) và SFT (E3).

Template lấy từ Bảng 1 của bài báo DeepSeek-R1 (arXiv 2501.12948).
Cả nhóm import từ file này để ba thực nghiệm dùng đúng một prompt.
"""

TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the "
    "Assistant solves it. The assistant first thinks about the reasoning process in "
    "the mind and then provides the user with the answer. The reasoning process and "
    "answer are enclosed within <think> </think> and <answer> </answer> tags, "
    "respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>. User: {problem} Assistant:"
)


def build_prompt(problem: str) -> str:
    return TEMPLATE.format(problem=problem.strip())


def build_completion(thinking: str, answer: str) -> str:
    """Chuỗi đích cho SFT. Bắt đầu bằng dấu cách vì prompt kết thúc ở 'Assistant:'."""
    return f" <think>\n{thinking.strip()}\n</think>\n<answer>\n{answer.strip()}\n</answer>"
