r"""Xem hàm chấm điểm hoạt động thực tế thế nào. Không cần GPU.

  python -m src.rl.inspect_reward                              # bảng các cặp đáp án mẫu
  python -m src.rl.inspect_reward --pair '50\%' '50'           # thử cặp của bạn: (đáp án mô hình, đáp án chuẩn)
  python -m src.rl.inspect_reward --dataset                    # chạy trên tập m1nhch1nh/math-r1-2400
"""
import argparse
import re
from collections import Counter

from src.rl.answer_utils import HAS_MATH_VERIFY, _normalize, answers_match, extract_answer
from src.rl.rewards import format_ok

SAMPLE_PAIRS = [
    ("50", "50\\%"), ("50\\%", "50"), ("a b", "ab"), ("2 \\sqrt{3}", "2\\sqrt{3}"),
    ("x - 1", "x-1"), ("(1, 2)", "(1,2)"), ("\\frac{1}{2}", "0.5"), ("\\frac{2}{4}", "\\frac{1}{2}"),
    ("1,000", "1000"), ("5\\text{ cm}", "5"), ("\\left( 1 \\right)", "(1)"), ("4", "5"),
]


def show_pairs(pairs):
    print(f"math-verify: {'ĐÃ cài' if HAS_MATH_VERIFY else 'CHƯA cài (chỉ so khớp chuỗi/số)'}\n")
    print(f"{'mô hình':22}{'chuẩn':18}{'chuẩn hoá (mô hình | chuẩn)':36}kết quả")
    for pred, gold in pairs:
        norm = f"{_normalize(pred)!r} | {_normalize(gold)!r}"
        print(f"{pred!r:22}{gold!r:18}{norm:36}{'ĐÚNG (1.0)' if answers_match(pred, gold) else 'SAI (0.0)'}")


def check_rows(rows, show=15):
    """rows: list dict có 'completion' và 'answer'. Trả về (tỷ lệ khớp, tỷ lệ đúng định dạng)."""
    ok = fmt = 0
    bad = []
    for r in rows:
        pred = extract_answer(r["completion"])
        if answers_match(pred, r["answer"]):
            ok += 1
        else:
            bad.append((r["answer"], pred))
        fmt += format_ok(r["completion"])
    n = max(len(rows), 1)
    print(f"Số bài: {len(rows)} | khớp đáp án: {ok} ({ok/n:.1%}) | đúng định dạng: {fmt} ({fmt/n:.1%})")
    print(f"Các bài KHÔNG khớp (tối đa {show}), dạng (đáp án chuẩn, đáp án trích từ completion):")
    for g, p in bad[:show]:
        print("  ", repr(g), "|", repr(p))
    return ok / n, fmt / n


def show_dataset(n):
    from datasets import load_dataset

    ds = load_dataset("m1nhch1nh/math-r1-2400", split="train")
    print("Cột:", ds.column_names, "| số dòng:", len(ds))
    rows = [ds[i] for i in range(min(n, len(ds)))]
    pats = {r"\\%": "có \\%", r"\\text": "có \\text", r"\\frac": "có \\frac", r"\\sqrt": "có \\sqrt",
            r"\\pi": "có \\pi", r",": "có dấu phẩy", r"[()\[\]]": "có ngoặc"}
    cnt = Counter()
    for r in rows:
        for p, name in pats.items():
            if re.search(p, r["answer"]):
                cnt[name] += 1
        if re.fullmatch(r"-?\d+(\.\d+)?", r["answer"].strip()):
            cnt["số nguyên/thập phân thuần"] += 1
    print("\nHình dạng đáp án chuẩn:", dict(cnt))
    print("Ví dụ có \\% hoặc \\text:", [r["answer"] for r in rows if re.search(r"\\%|\\text", r["answer"])][:8])
    print("\n--- Chấm lại lời giải của R1 bằng hàm reward (kỳ vọng ~100%: SV3 đã lọc R1 đúng) ---")
    check_rows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, action="append", metavar=("MO_HINH", "CHUAN"))
    ap.add_argument("--dataset", action="store_true")
    ap.add_argument("--n", type=int, default=2400)
    a = ap.parse_args()
    if a.dataset:
        show_dataset(a.n)
    else:
        show_pairs([tuple(p) for p in a.pair] if a.pair else SAMPLE_PAIRS)