r"""Lấy TOÀN BỘ đáp án của 2.400 bài trong m1nhch1nh/math-r1-2400 và kiểm tra hàm chấm trên đó.

  python -m src.rl.dump_answers                 # ghi tests/fixtures/answers_2400.csv, in thống kê + MỌI bài không khớp
  python -m src.rl.dump_answers --show 30       # chỉ in 30 bài không khớp đầu tiên
  python -m src.rl.dump_answers --repo user/ten # tập dữ liệu khác

CSV (mở bằng Excel được): idx, gold (đáp án chuẩn), r1_answer (cột r1_answer của dataset),
pred (đáp án trích từ lời giải R1 trong cột completion), match (hàm chấm cho 1/0).
Đây là đáp án của R1 trong dataset, chưa phải đáp án của mô hình do nhóm huấn luyện.
"""
import argparse
import csv
import os
import re
from collections import Counter

from src.rl.answer_utils import HAS_MATH_VERIFY, answers_match, extract_answer

DEFAULT_OUT = os.path.join("tests", "fixtures", "answers_2400.csv")

SHAPES = {
    "số thuần": r"-?\d+(?:\.\d+)?",
    "phân số \\frac": r".*\\frac.*", "căn \\sqrt": r".*\\sqrt.*", "\\pi": r".*\\pi.*",
    "có \\text": r".*\\text.*", "có \\%": r".*\\%.*", "có ngoặc": r".*[()\[\]].*",
    "có dấu phẩy": r".*,.*", "có \\begin (ma trận...)": r".*\\begin.*", "có dấu =": r".*=.*",
}


def build_rows(ds):
    rows = []
    for i in range(len(ds)):
        r = ds[i]
        pred = extract_answer(r["completion"])
        rows.append({
            "idx": r.get("source_index", i),
            "gold": r["answer"],
            "r1_answer": r.get("r1_answer", ""),
            "pred": "" if pred is None else pred,
            "match": int(answers_match(pred, r["answer"])),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="m1nhch1nh/math-r1-2400")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--show", type=int, default=None, help="số bài không khớp cần in (mặc định: tất cả)")
    a = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(a.repo, split="train")
    print("Cột:", ds.column_names, "| số bài:", len(ds), "| math-verify:", "có" if HAS_MATH_VERIFY else "KHÔNG")
    rows = build_rows(ds)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "gold", "r1_answer", "pred", "match"])
        w.writeheader()
        w.writerows(rows)
    print("Đã ghi:", a.out)

    cnt = Counter()
    for r in rows:
        for name, pat in SHAPES.items():
            if re.fullmatch(pat, r["gold"].strip(), re.DOTALL):
                cnt[name] += 1
    print("\nHình dạng đáp án chuẩn (một bài có thể thuộc nhiều nhóm):")
    for k, v in cnt.most_common():
        print(f"  {k:28}{v}")

    bad = [r for r in rows if not r["match"]]
    n = len(rows)
    print(f"\nKhớp: {n - len(bad)}/{n} ({(n - len(bad)) / n:.2%}) | không khớp: {len(bad)}")
    for r in (bad if a.show is None else bad[:a.show]):
        print(f"  idx={r['idx']}  gold={r['gold']!r}  |  pred={r['pred']!r}")


if __name__ == "__main__":
    main()