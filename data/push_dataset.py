"""Đẩy tập đã dựng sẵn (data/processed/math_r1_2400.jsonl) lên Hugging Face Hub, kèm dataset card.

Chạy:
  python data/push_dataset.py --repo <hf-user>/math-r1-2400
Cần đăng nhập trước: hf auth login (token quyền write).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD = """---
license: apache-2.0
language: [en]
task_categories: [text-generation]
tags: [math, reasoning, deepseek-r1, distillation]
size_categories: [1K<n<10K]
---
# math-r1-2400

Tập huấn luyện chung của nhóm (E2: GRPO, E3: SFT), gồm {n_final} bài MATH lấy từ
[rasbt/math_distill](https://huggingface.co/datasets/rasbt/math_distill) (`{source}`, giấy phép Apache-2.0).

## Cột
| Cột | Ý nghĩa |
|---|---|
| `prompt` | Đầu vào, theo template Bảng 1 của bài báo DeepSeek-R1 |
| `answer` | Đáp án gốc của MATH, dùng để tính reward / chấm điểm |
| `completion` | Lời giải của DeepSeek-R1 dạng `<think>...</think><answer>\\boxed{{...}}</answer>`, **chỉ dùng cho SFT (E3)**. GRPO (E2) không được dùng cột này |
| `problem` | Đề bài gốc |
| `r1_answer` | Đáp án R1 trích từ `\\boxed{{}}` |
| `source_index` | Chỉ số trong file gốc |
| `n_prompt_tokens`, `n_target_tokens` | Số token theo tokenizer `{tokenizer}` |

## Cách lọc
- Bài gốc: {n_raw}
- Trùng đề: {n_duplicate}; thiếu trường hoặc thiếu `\\boxed{{}}`: {n_missing_field_or_boxed}
- Lời giải dài quá {max_target_tokens} token (hoặc tổng quá {max_total_tokens}): {n_too_long}
- R1 giải sai (kiểm bằng math-verify): {n_r1_wrong}
- Đạt mọi bộ lọc: {n_passed_all_filters}, lấy ngẫu nhiên {n_final} bài với seed {seed}
- Số token lời giải: trung bình {target_tokens_mean}, trung vị {target_tokens_median}, tối đa {target_tokens_max}

Hạn chế: lọc theo độ dài làm tập nghiêng về các bài dễ hơn.

Tái lập: `python data/prepare_dataset.py --seed {seed}`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="vd <hf-user>/math-r1-2400")
    ap.add_argument("--file", default=str(ROOT / "data" / "processed" / "math_r1_2400.jsonl"))
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    from datasets import Dataset
    from huggingface_hub import HfApi

    rows = [json.loads(l) for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    stats = json.loads((Path(args.file).parent / "stats.json").read_text(encoding="utf-8"))
    assert len(rows) == stats["n_final"], f"Số dòng {len(rows)} khác stats.json {stats['n_final']}"

    Dataset.from_list(rows).push_to_hub(args.repo, split="train", private=args.private)
    api = HfApi()
    api.upload_file(path_or_fileobj=CARD.format(**stats).encode("utf-8"), path_in_repo="README.md",
                    repo_id=args.repo, repo_type="dataset", commit_message="Add dataset card")
    api.upload_file(path_or_fileobj=json.dumps(stats, indent=2, ensure_ascii=False).encode("utf-8"),
                    path_in_repo="stats.json", repo_id=args.repo, repo_type="dataset",
                    commit_message="Add filtering stats")
    print(f"Đã đẩy {len(rows)} dòng lên https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()

