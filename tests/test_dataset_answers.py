"""Kiểm tra hàm chuẩn hoá/chấm trên TOÀN BỘ 2.400 đáp án thật (đọc từ file CSV, không cần mạng).

Tạo file CSV một lần bằng:  python -m src.rl.dump_answers
(file tests/fixtures/answers_2400.csv nên được commit để cả nhóm cùng chạy được test này).
"""
import csv
import os
import unittest

from src.rl.answer_utils import HAS_MATH_VERIFY, _normalize, answers_match

CSV_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "answers_2400.csv")
# Không có math-verify thì một số dạng khó (khoảng, ma trận...) không so được, nên ngưỡng thấp hơn.
MIN_RATE = 0.995 if HAS_MATH_VERIFY else 0.97


def _rows():
    with open(CSV_PATH, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(os.path.exists(CSV_PATH), "chưa có tests/fixtures/answers_2400.csv: chạy python -m src.rl.dump_answers")
class TestAgainstDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = _rows()

    def test_size(self):
        self.assertEqual(len(self.rows), 2400)

    def test_gold_matches_itself(self):
        bad = [r["gold"] for r in self.rows if not answers_match(r["gold"], r["gold"])]
        self.assertEqual(bad, [], f"đáp án chuẩn không khớp chính nó: {bad[:10]}")

    def test_normalize_nonempty_and_idempotent(self):
        for r in self.rows:
            for key in ("gold", "pred"):
                s = r[key]
                if not s:
                    continue
                n = _normalize(s)
                self.assertTrue(n, f"chuẩn hoá ra rỗng: {s!r}")
                self.assertEqual(_normalize(n), n, f"không idempotent: {s!r}")

    def test_gold_vs_r1_pred(self):
        bad = [(r["idx"], r["gold"], r["pred"]) for r in self.rows if not answers_match(r["pred"], r["gold"])]
        rate = 1 - len(bad) / len(self.rows)
        shown = "\n".join(f"  idx={i} gold={g!r} pred={p!r}" for i, g, p in bad[:25])
        self.assertGreaterEqual(rate, MIN_RATE, f"khớp {rate:.2%} < {MIN_RATE:.1%}; {len(bad)} bài lỗi, ví dụ:\n{shown}")


if __name__ == "__main__":
    unittest.main()