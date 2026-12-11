"""Trích đáp án từ thẻ <answer> và so khớp với đáp án chuẩn (MATH / GSM8K).

Thứ tự so khớp trong answers_match:
  1. giống hệt sau chuẩn hoá  2. phần trăm như giá trị (50% == 0.5)  3. so số
  4. bỏ tiền tố "x=" khi chỉ một bên có  5. đáp án thuần chữ: so không phân biệt hoa/thường
  6. math-verify (nếu đã cài), trừ khi hai chữ/số bị ngăn cách chỉ bằng khoảng trắng ("a b" != "ab")
Không có math-verify thì chỉ dùng bước 1-5.

Các quy ước chấm NỚI LỎNG (ghi vào báo cáo, phần Methods): bỏ qua đơn vị trong \\text{...},
ký hiệu độ, ký hiệu $ tiền tệ, cách viết \\frac 12 / \\dfrac / 1/2.
Phần trăm được đổi sang giá trị thực (50\\% == 0.5, nhưng 50\\% != 50).
"""
import os
import re
from typing import Optional

try:  # pragma: no cover - phụ thuộc môi trường
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAS_MATH_VERIFY = True
except Exception:  # pragma: no cover
    HAS_MATH_VERIFY = False

_NO_TIMEOUT = os.name == "nt"   # Math-Verify dùng multiprocessing trên Windows, gây overhead lớn cho từng phép so sánh.

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_AMBIGUOUS_GAP_RE = re.compile(r"[A-Za-z0-9]\s+[A-Za-z0-9]")
_MATH_FUNCTION_APPLICATION_RE = re.compile(
    r"\\(?:arc(?:sin|cos|tan)|sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|log|ln|exp)"
    r"\s+(?:[A-Za-z0-9]+|\\[A-Za-z]+|\([^()]*\))"
)
_LETTERS_RE = re.compile(r"[A-Za-z ]+")
_BASE_SUFFIX_RE = re.compile(r"(-?(?:\d+(?:\.\d*)?|\.\d+))_(\d+)$")


# ---------------------------------------------------------------- trích đáp án
def last_boxed(text: str) -> Optional[str]:
    """Nội dung của \\boxed{...} cuối cùng (xử lý ngoặc lồng nhau)."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None

    start = matches[-1].end() - 1
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j]
    return None  # ngoặc không đóng (bị cắt cụt)


def extract_answer(completion: str) -> Optional[str]:
    """Đáp án trong thẻ <answer> đầu tiên; nếu bên trong có \\boxed thì lấy nội dung boxed."""
    m = ANSWER_RE.search(completion)
    if not m:
        return None
    inner = m.group(1).strip()
    boxed = last_boxed(inner)
    out = (boxed if boxed is not None else inner).strip()
    return out or None


# ---------------------------------------------------------------- chuẩn hoá
def _normalize(s: str) -> str:
    s = str(s).strip().strip("$").strip()
    s = s.replace("\\displaystyle", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(?:mbox|textbf|textit|mathrm|mathbf)\{", r"\\text{", s)    # các kiểu viết chữ -> \text
    s = re.sub(r"(?<!\\)\\ ", "", s)                       # "\ " (không đụng "\\" xuống dòng của ma trận)
    s = re.sub(r"\\(?:left|right)(?![A-Za-z])", "", s)     # \left( \right) \left\{ ...
    for tok in ("\\!", "\\,", "\\;", "\\:", "\\qquad", "\\quad"):
        s = s.replace(tok, "")
    for tok in ("^\\circ", "^{\\circ}", "\\degree", "°"):  # độ
        s = s.replace(tok, "")
    s = s.replace("\\$", "").replace("$", "")              # tiền tệ
    s = s.replace("\\%", "%")                             # giữ dấu % để đổi sang giá trị thực
    s = re.sub(r"(?<=\d)\{,\}(?=\d)", ",", s)              # 1{,}000 -> 1,000
    # đơn vị đứng cuối: "12 \text{ gm}", "10\text{ cm}^2", "5\sqrt{2}\text{ cm}" -> bỏ phần đơn vị
    m = re.fullmatch(r"(.+?)\s*\\text\{[^{}]*\}(?:\^\{?\d\}?)?", s)
    if m and re.search(r"\d|\\[A-Za-z]+", m.group(1)):
        s = m.group(1)
    s = re.sub(r"\\text\{\s*([^{}]*?)\s*\}", r"\1", s)     # \text{odd} -> odd
    s = re.sub(r"(?<=\d)\s+(?=[A-Za-z])", "", s)           # "5 cm" -> "5cm", "2 x" -> "2x"
    s = re.sub(r"\\frac\s*(\d)\s*(\d)(?!\d)", r"\\frac{\1}{\2}", s)            # \frac 35 -> \frac{3}{5}
    s = re.sub(r"\\sqrt\s*(\d+)", r"\\sqrt{\1}", s)                            # \sqrt 2 -> \sqrt{2}
    s = re.sub(r"(?<![\w.])(-?)(\d+)/(\d+)(?![\w.])", r"\1\\frac{\2}{\3}", s)  # -1/5 -> -\frac{1}{5}
    s = re.sub(r"([\^_])\{(\w)\}", r"\1\2", s)                                 # x^{2} -> x^2
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*([^\w\s])\s*", r"\1", s)               # bỏ khoảng trắng quanh ký tự không phải chữ/số
    s = s.strip().rstrip(".")
    m = re.fullmatch(r"\(?([A-Ea-e])\)?", s)               # (C) -> C
    if m:
        s = m.group(1).upper()
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):     # 1,000 -> 1000
        s = s.replace(",", "")
    return s


def _to_float(s: str) -> Optional[float]:
    try:
        m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s) or re.fullmatch(r"(-?)(\d+)/(\d+)", s)
        if m:
            return (-1 if m.group(1) else 1) * float(m.group(2)) / float(m.group(3))
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
            return float(s)
        return None
    except (ValueError, ZeroDivisionError):
        return None


def _pct_value(s) -> Optional[float]:
    """"50%" hoặc "50\\%" -> 0.5, ngược lại None."""
    m = re.fullmatch(r"\s*\$?\s*(-?[\d.]+)\s*(?:\\%|%)\s*\$?\s*", str(s))
    try:
        return float(m.group(1)) / 100 if m else None
    except ValueError:
        return None


def _has_ambiguous_gap(s: str) -> bool:
    """Keep ordinary spaced operands apart, but allow spaced LaTeX function arguments."""
    s = _MATH_FUNCTION_APPLICATION_RE.sub("", s)
    return bool(_AMBIGUOUS_GAP_RE.search(s))


def _compare_base_suffix(a: str, b: str) -> Optional[bool]:
    """Allow an omitted radix suffix when the prompt's target base is explicit in the gold answer."""
    match_a, match_b = _BASE_SUFFIX_RE.fullmatch(a), _BASE_SUFFIX_RE.fullmatch(b)
    if not match_a and not match_b:
        return None
    if match_a and match_b:
        return False

    match = match_a or match_b
    bare = b if match_a else a
    number, base_text = match.group(1), match.group(2)
    base = int(base_text)
    digits = number.lstrip("-").replace(".", "")
    if not (2 <= base <= 36 and digits and all(int(digit) < base for digit in digits)):
        return False
    return number == bare


def _strip_var(s: str) -> Optional[str]:
    """"x=5" -> "5" (chỉ biến một chữ cái, có thể có chỉ số); không phải dạng đó thì None."""
    m = re.fullmatch(r"[A-Za-z](?:_\w+)?=([^=]+)", s)
    return m.group(1) if m else None


def _mv_equal(gold: str, pred: str) -> bool:
    kw_p = {"parsing_timeout": None} if _NO_TIMEOUT else {}
    kw_v = {"timeout_seconds": None} if _NO_TIMEOUT else {}
    try:
        try:
            g = _mv_parse(f"${gold}$", **kw_p)
            p = _mv_parse(f"${pred}$", **kw_p)
            return bool(g and p and _mv_verify(g, p, **kw_v))
        except TypeError:  # phiên bản math-verify cũ không có tham số timeout
            g, p = _mv_parse(f"${gold}$"), _mv_parse(f"${pred}$")
            return bool(g and p and _mv_verify(g, p))
    except Exception:
        return False


# ---------------------------------------------------------------- so khớp
def answers_match(pred: Optional[str], gold: Optional[str]) -> bool:
    if pred is None or gold is None:
        return False
    pred, gold = str(pred), str(gold)
    a, b = _normalize(pred), _normalize(gold)
    if not a or not b:
        return False
    if a == b:
        return True

    pred_pct, gold_pct = _pct_value(pred), _pct_value(gold)
    if pred_pct is not None and gold_pct is not None:
        return abs(pred_pct - gold_pct) < 1e-9
    if pred_pct is not None:
        other = _to_float(b)
        return other is not None and abs(pred_pct - other) < 1e-9
    if gold_pct is not None:
        other = _to_float(a)
        return other is not None and abs(gold_pct - other) < 1e-9

    base_match = _compare_base_suffix(a, b)
    if base_match is not None:
        return base_match

    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) < 1e-6 * max(1.0, abs(fb))

    ra, rb = _strip_var(a), _strip_var(b)                    # "x=5" so với "5"
    if (ra is None) != (rb is None):
        return answers_match(a if ra is None else ra, b if rb is None else rb)

    if _LETTERS_RE.fullmatch(a) and _LETTERS_RE.fullmatch(b):  # đáp án thuần chữ: "Odd" == "odd", "a b" != "ab"
        return a.lower() == b.lower()

    if HAS_MATH_VERIFY:
        if _has_ambiguous_gap(a) or _has_ambiguous_gap(b):
            return False                                     # "1 2" không được coi là "12"
        return _mv_equal(gold, pred)
    return False