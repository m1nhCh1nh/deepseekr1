"""Chấm điểm: trích đáp án, so khớp với đáp án đúng, các metric phụ.

Thay đổi so với bản cũ:
  * clean_text(): cắt văn bản tại token EOS và bỏ token đặc biệt (trước đây
    chuỗi <|endoftext|> đệm làm sai độ dài và làm sai bước "lấy dòng cuối").
  * extract_answer(): nếu mô hình R1 chưa kịp đóng </think> (bị cắt vì hết
    token) thì coi như KHÔNG có đáp án, thay vì lấy bừa một dòng trong phần suy luận.
  * math_equal(): bọc đáp án trong $...$ trước khi đưa vào math-verify (không bọc
    thì \\dfrac, tuple, "p - q" ... bị parse thất bại => chấm sai oan).
  * majority_answer(): bỏ phiếu theo dạng đã chuẩn hóa ("$18" == "18").
  * score_question(): thêm truncation_rate và no_answer_rate.
  * extract_answer(finished=...): mẫu mở <think> mà không đóng chỉ bị coi là không có
    đáp án khi nó bị cắt vì hết token. Mẫu đã tự kết thúc thì vẫn trích đáp án
    (\\boxed, ####, dòng cuối) sau khi bỏ các thẻ lạc.
"""
import re
from collections import Counter
from typing import Any, Dict, List, Optional

REFLECTION_WORDS = [
    "wait", "mistake", "however", "but", "retry",
    "error", "verify", "wrong", "evaluate", "check"
]

# Chuỗi EOS của hai họ mô hình (Qwen và DeepSeek-R1-Distill).
EOS_STRINGS = ["<｜end▁of▁sentence｜>", "<|endoftext|>", "<|im_end|>"]
OTHER_SPECIAL_STRINGS = ["<｜begin▁of▁sentence｜>", "<|im_start|>", "<｜User｜>", "<｜Assistant｜>"]


# --------------------------------------------------------------------------
# Làm sạch văn bản
# --------------------------------------------------------------------------
def has_eos(text: str) -> bool:
    return any(tok in (text or "") for tok in EOS_STRINGS)


def clean_text(text: str) -> str:
    """Cắt tại EOS đầu tiên và xóa các token đặc biệt còn sót."""
    if not text:
        return ""
    cut = len(text)
    for tok in EOS_STRINGS:
        i = text.find(tok)
        if i != -1:
            cut = min(cut, i)
    text = text[:cut]
    for tok in OTHER_SPECIAL_STRINGS:
        text = text.replace(tok, "")
    return text


# --------------------------------------------------------------------------
# Trích đáp án
# --------------------------------------------------------------------------
def _last_boxed(text: str) -> Optional[str]:
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth, end = 1, start
    while end < len(text) and depth:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    if depth == 0:
        return text[start:end - 1].strip()
    return None


def extract_answer(text: str, finished: Optional[bool] = None) -> str:
    """Thứ tự ưu tiên: <answer>...</answer> > \\boxed{...} > '#### x' > dòng cuối.

    `finished`: mẫu có tự kết thúc (gặp EOS) không. Chỉ dùng cho mẫu mở <think> mà không
    đóng: True => vẫn trích đáp án; False hoặc None (không biết) => coi là không có đáp án.
    """
    text = clean_text(text)
    if not text.strip():
        return ""

    blocks = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    if blocks:
        text = blocks[-1].strip()
    else:
        stripped = text.lstrip()
        if stripped.startswith("<think>"):
            if "</think>" in stripped:
                text = stripped.split("</think>")[-1]
            elif finished:
                # Tự kết thúc nhưng quên đóng </think> (hoặc đóng nhầm bằng </answer>).
                text = re.sub(r"</?(?:think|answer)>", "", stripped, flags=re.I)
                if not text.strip():
                    return ""
            else:
                return ""            # chưa suy luận xong (bị cắt) => không có đáp án

    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed

    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        return hash_matches[-1].strip()

    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else text.strip()


# --------------------------------------------------------------------------
# So khớp đáp án
# --------------------------------------------------------------------------
def normalize_numeric(value: str) -> Optional[str]:
    """GSM8K: lấy số đầu tiên (hoặc số sau dấu '=' cuối cùng nếu là biểu thức)."""
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"^(answer|the answer is)\s*[:=]?\s*", "", s, flags=re.I)
    if "=" in s:
        s = s.split("=")[-1]
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        x = float(m.group(0))
        if x.is_integer():
            return str(int(x))
        return f"{x:.10g}"
    except Exception:
        return m.group(0)


def _strict_number(s: str) -> Optional[float]:
    s = s.strip().replace(",", "").replace("$", "").replace("\\$", "")
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        return float(s)
    return None


def gsm8k_equal(prediction: str, gold: str, finished: Optional[bool] = None) -> bool:
    p = normalize_numeric(extract_answer(prediction, finished))
    g = normalize_numeric(gold)
    return p is not None and g is not None and p == g


def _latex(s: str) -> str:
    s = s.strip().strip("$").strip()
    return f"${s}$"


def math_equal(prediction: str, gold: str, finished: Optional[bool] = None) -> bool:
    pred = extract_answer(prediction, finished)
    gold = extract_answer(gold)
    if not pred.strip():
        return False

    try:
        from math_verify import parse, verify
        parsed_gold = parse(_latex(gold))
        parsed_pred = parse(_latex(pred))
        if parsed_gold and parsed_pred and verify(parsed_gold, parsed_pred):
            return True
    except Exception:
        pass

    pn = re.sub(r"\s+", "", pred).replace("\\,", "").replace("$", "")
    gn = re.sub(r"\s+", "", gold).replace("\\,", "").replace("$", "")
    if pn == gn:
        return True

    a, b = _strict_number(pred), _strict_number(gold)
    return a is not None and b is not None and abs(a - b) < 1e-9


def is_correct(prediction: str, gold: str, dataset_name: str,
               finished: Optional[bool] = None) -> bool:
    if dataset_name.lower().startswith("gsm"):
        return gsm8k_equal(prediction, gold, finished)
    return math_equal(prediction, gold, finished)


# --------------------------------------------------------------------------
# Metric phụ
# --------------------------------------------------------------------------
def has_valid_format(text: str, format_type: str = "tags") -> bool:
    """Kiểm tra output theo format được prompt yêu cầu."""
    text = clean_text(text)
    if not text:
        return False
    if format_type == "boxed":
        final_text = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
        boxed = _last_boxed(final_text)
        return boxed is not None and bool(boxed.strip())
    if format_type != "tags":
        raise ValueError(f"Unknown format type: {format_type}")

    think_open = text.find("<think>")
    think_close = text.find("</think>")
    answer_open = text.find("<answer>")
    answer_close = text.find("</answer>")
    return (
        think_open >= 0 and think_close > think_open
        and answer_open > think_close and answer_close > answer_open
    )


def reflection_count(text: str) -> int:
    lower = clean_text(text).lower()
    return sum(len(re.findall(rf"\b{re.escape(word)}\b", lower)) for word in REFLECTION_WORDS)


def _vote_key(answer: str, dataset_name: Optional[str]) -> str:
    if dataset_name and dataset_name.lower().startswith("gsm"):
        n = normalize_numeric(answer)
        if n is not None:
            return n
    s = re.sub(r"\s+", "", answer)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac")
    s = s.replace("\\tfrac", "\\frac").replace("$", "").replace("\\!", "").replace("\\,", "")
    return s


def majority_answer(predictions: List[str], dataset_name: Optional[str] = None,
                    finished: Optional[List[bool]] = None) -> str:
    """Đáp án được bỏ phiếu nhiều nhất (bỏ qua mẫu không có đáp án). Hòa => mẫu đến trước."""
    fin = list(finished) if finished is not None else [None] * len(predictions)
    answers = [extract_answer(x, f) for x, f in zip(predictions, fin)]
    answers = [re.sub(r"\s+", " ", x).strip() for x in answers if x.strip()]
    if not answers:
        return ""
    keys = [_vote_key(a, dataset_name) for a in answers]
    counts = Counter(keys)
    best = max(counts.values())
    for a, k in zip(answers, keys):
        if counts[k] == best:
            return a
    return ""


def score_question(
    predictions: List[str],
    gold: str,
    dataset_name: str,
    max_new_tokens: Optional[int] = None,     # giữ lại cho tương thích, không dùng
    finished: Optional[List[bool]] = None,
    format_type: str = "tags",
) -> Dict[str, Any]:
    preds = [clean_text(p) for p in predictions]
    n = len(preds)
    fin = list(finished) if finished is not None else [None] * n
    correctness = [is_correct(p, gold, dataset_name, f) for p, f in zip(preds, fin)]
    result = {
        "n_samples": n,
        "pass@1": (sum(correctness) / n) if n else 0.0,   # trung bình đúng của n mẫu
        "format_accuracy": (sum(has_valid_format(p, format_type) for p in preds) / n) if n else 0.0,
        "avg_generation_chars": (sum(len(p) for p in preds) / n) if n else 0.0,
        "avg_reflection_words": (sum(reflection_count(p) for p in preds) / n) if n else 0.0,
        "no_answer_rate": (sum(1 for p, f in zip(preds, fin) if not extract_answer(p, f).strip()) / n) if n else 0.0,
        "sample_correctness": correctness,
        "cons@k": {},
    }
    if finished is not None and n:
        result["truncation_rate"] = sum(1 for f in finished if not f) / n
    for k in (1, 4, 8, 16):
        if n >= k:
            voted = majority_answer(preds[:k], dataset_name, fin[:k])
            result["cons@k"][str(k)] = float(bool(voted) and is_correct(voted, gold, dataset_name))
    return result


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Trung bình metric trên các câu (mỗi row là 1 câu đã có 'metrics')."""
    if not rows:
        return {}
    def mean(vals):
        vals = list(vals)
        return sum(vals) / len(vals) if vals else float("nan")
    out = {
        "pass@1": mean(r["metrics"]["pass@1"] for r in rows),
        "format_accuracy": mean(r["metrics"]["format_accuracy"] for r in rows),
        "avg_generation_chars": mean(r["metrics"]["avg_generation_chars"] for r in rows),
        "avg_generation_tokens": mean(r.get("avg_generation_tokens", 0) for r in rows),
        "avg_reflection_words": mean(r["metrics"]["avg_reflection_words"] for r in rows),
        "no_answer_rate": mean(r["metrics"].get("no_answer_rate", 0.0) for r in rows),
    }
    tr = [r["metrics"]["truncation_rate"] for r in rows if "truncation_rate" in r["metrics"]]
    if tr:
        out["truncation_rate"] = mean(tr)
    for limit in ("256", "512", "1024", "2048"):
        vals = [r["length_analysis"][limit]["pass@1"] for r in rows if limit in r.get("length_analysis", {})]
        if vals:
            out[f"pass@1_max_tokens_{limit}"] = mean(vals)
    for k in ("1", "4", "8", "16"):
        vals = [r["metrics"]["cons@k"][k] for r in rows if k in r["metrics"]["cons@k"]]
        if vals:
            out[f"cons@{k}"] = mean(vals)
    return out
