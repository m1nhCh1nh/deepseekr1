"""Template prompt (Bảng 1 của bài báo DeepSeek-R1).

DÙNG CHUNG cho mô hình nền, GRPO (E2) và SFT (E3). SV3 import file này để hai bên
giống hệt nhau từng ký tự. Chỉ sửa file này khi cả nhóm đã đồng ý.
"""

TEMPLATE = (
    "A conversation between User and Assistant. The user asks a question, and the "
    "Assistant solves it. The assistant first thinks about the reasoning process in "
    "the mind and then provides the user with the answer. The reasoning process and "
    "answer are enclosed within <think> </think> and <answer> </answer> tags, "
    "respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>.\n"
    "User: {question}\n"
    "Assistant:"
)


def build_prompt(question: str) -> str:
    return TEMPLATE.format(question=question.strip())
