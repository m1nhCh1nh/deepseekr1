"""Hàm phần thưởng cho GRPO (E2) và các chỉ số theo dõi.

Chữ ký theo TRL: f(prompts, completions, **kwargs) -> list[float]. Các cột còn lại của
dataset (ở đây là `answer`) được TRL truyền vào kwargs, đã lặp theo từng phản hồi.

Ba hàm luôn được truyền vào trainer để log luôn cùng một bộ khoá:
  accuracy_reward  : 1 nếu đáp án trong <answer> khớp đáp án chuẩn
  format_reward    : 1 nếu đủ thẻ <think>...</think><answer>...</answer> đúng thứ tự
  reflection_count : số từ phản tư trong phản hồi (chỉ theo dõi, trọng số 0)
Ablation "bỏ format" chỉ đổi trọng số format_reward từ 1 xuống 0, nên log vẫn có tỷ lệ
đúng định dạng để so sánh.
"""
import re
from typing import List, Optional

from .answer_utils import answers_match, extract_answer

# 10 từ/cụm phản tư. TẠM THỜI: đồng bộ với danh sách trong src/eval của SV1 khi SV1 chốt.
REFLECTION_WORDS = [
    "wait", "hmm", "but", "however", "alternatively",
    "recheck", "verify", "check", "mistake", "let me",
]
_REFLECTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in REFLECTION_WORDS) + r")\b", re.IGNORECASE
)

_FORMAT_RE = re.compile(r"^\s*<think>(.+?)</think>\s*<answer>(.+?)</answer>", re.DOTALL)
_TAGS = ("<think>", "</think>", "<answer>", "</answer>")

# True: sau </answer> không được còn chữ nào. Mặc định False vì mô hình nền hay không
# phát EOS ngay sau </answer>; muốn khắt khe hơn thì bật qua config reward.format_strict_end.
FORMAT_STRICT_END = False


def set_format_strict_end(flag: bool) -> None:
    global FORMAT_STRICT_END
    FORMAT_STRICT_END = bool(flag)


def _text(c) -> str:
    """TRL có thể đưa completion dạng chuỗi hoặc [{'role','content'}]."""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return c[-1].get("content", "") if c else ""
    if isinstance(c, dict):
        return c.get("content", "")
    return str(c)


def format_ok(text: str, strict_end: bool = False) -> bool:
    if any(text.count(t) != 1 for t in _TAGS):
        return False
    m = _FORMAT_RE.match(text)
    if not m or not m.group(1).strip() or not m.group(2).strip():
        return False
    if strict_end and text[m.end():].strip():
        return False
    return True


def accuracy_reward(prompts, completions, answer, **kwargs) -> List[float]:
    if len(completions) != len(answer):
        raise ValueError(
            f"completions and answer must have the same length "
            f"(got {len(completions)} and {len(answer)})"
        )
    out = []
    for c, gold in zip(completions, answer):
        pred = extract_answer(_text(c))
        out.append(1.0 if answers_match(pred, gold) else 0.0)
    return out


def format_reward(prompts, completions, **kwargs) -> List[float]:
    return [1.0 if format_ok(_text(c), FORMAT_STRICT_END) else 0.0 for c in completions]


def reflection_count(prompts, completions, **kwargs) -> List[float]:
    return [float(len(_REFLECTION_RE.findall(_text(c)))) for c in completions]


def make_reward_funcs(use_format_reward: bool = True, format_weight: Optional[float] = None):
    """Trả về (danh sách hàm, danh sách trọng số) để truyền vào GRPOTrainer/GRPOConfig."""
    funcs = [accuracy_reward, format_reward, reflection_count]
    if format_weight is not None:
        fw = float(format_weight)
    else:
        fw = 1.0 if use_format_reward else 0.0
    weights = [1.0, fw, 0.0]
    return funcs, weights
