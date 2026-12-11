"""Dựng tập huấn luyện cho lần chạy GRPO phụ: cùng nguồn với math-r1-2400 nhưng KHÔNG lọc theo độ dài lời giải.

Mục đích: kiểm tra giả thuyết "GRPO kém trên MATH-500 vì tập math-r1-2400 thiên về bài dễ".
Tập math-r1-2400 chỉ giữ bài mà lời giải của R1 dài tối đa 900 token (cần cho SFT). GRPO chỉ dùng
đề bài và đáp án, nên ở đây bỏ bộ lọc đó, đồng thời bỏ luôn yêu cầu "R1 giải đúng".

Chỉ còn ba điều kiện: không trùng đề, có đề và đáp án, prompt dài tối đa --max_prompt_tokens
(bằng data.max_prompt_tokens trong configs/e2_grpo.yaml, để GRPO không loại thêm bài nào).

Chạy:
  python data/prepare_dataset_grpo.py
  python data/prepare_dataset_grpo.py --push <hf-user>/math-unfiltered-2400   # cần hf auth login

Đầu ra: data/processed/math_unfiltered_<n>.jsonl và data/processed/stats_grpo_unfiltered.json.
Cột: prompt (đã áp template), answer, problem, source_index, n_prompt_tokens, r1_target_tokens,
in_math_r1_2400. Không có cột completion.
"""
import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prompt import build_completion, build_prompt  # noqa: E402

SOURCE_REPO = "rasbt/math_distill"
SOURCE_FILE = "data/deepseek-r1-math-train.json"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/main/{SOURCE_FILE}"


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="File JSON đã tải sẵn (bỏ trống thì tự tải)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--max_prompt_tokens", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--old_set", default=str(ROOT / "data" / "processed" / "math_r1_2400.jsonl"),
                    help="Tập math-r1-2400 đã dựng, chỉ dùng để thống kê phần trùng (không có cũng được)")
    ap.add_argument("--push", default=None, help="Tên repo dataset trên Hub, vd user/math-unfiltered-2400")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):  # console Windows mặc định không in được tiếng Việt
        sys.stdout.reconfigure(encoding="utf-8")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.source) if args.source else out_dir / "raw_math_train.json"
    if not src.exists():
        print(f"Tải {SOURCE_URL} ...")
        urllib.request.urlretrieve(SOURCE_URL, src)
    raw = json.loads(src.read_text(encoding="utf-8"))

    old_idx = set()
    if Path(args.old_set).exists():
        with open(args.old_set, encoding="utf-8") as f:
            old_idx = {json.loads(line)["source_index"] for line in f if line.strip()}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    seen, cands = set(), []
    n_dup = n_missing = n_long_prompt = 0
    for i, ex in enumerate(raw):
        problem = (ex.get("problem") or "").strip()
        gold = (ex.get("gtruth_answer") or "").strip()
        if problem in seen:
            n_dup += 1
            continue
        seen.add(problem)
        if not problem or not gold:
            n_missing += 1
            continue
        prompt = build_prompt(problem)
        # Đếm giống src/rl/data.py (không tắt special tokens) để GRPO không lọc thêm
        n_prompt = len(tok(prompt)["input_ids"])
        if n_prompt > args.max_prompt_tokens:
            n_long_prompt += 1
            continue
        # Độ dài lời giải R1: chỉ để thống kê độ khó, không dùng để lọc và không đưa lời giải vào tập
        thinking = (ex.get("message_thinking") or "").strip()
        r1_tokens = None
        if thinking:
            r1_tokens = len(tok(build_completion(thinking, "\\boxed{0}"), add_special_tokens=False)["input_ids"]) + 1
        cands.append(
            {
                "source_index": i,
                "problem": problem,
                "answer": gold,
                "prompt": prompt,
                "n_prompt_tokens": n_prompt,
                "r1_target_tokens": r1_tokens,
                "in_math_r1_2400": i in old_idx,
            }
        )
        if (i + 1) % 2000 == 0:
            print(f"  đã duyệt {i + 1}/{len(raw)}, giữ {len(cands)}")

    random.Random(args.seed).shuffle(cands)
    final = cands[: args.n]
    if len(final) < args.n:
        print(f"CẢNH BÁO: chỉ có {len(final)} bài đạt điều kiện, ít hơn {args.n}")

    r1 = sorted(x["r1_target_tokens"] for x in final if x["r1_target_tokens"] is not None)
    stats = {
        "source": f"{SOURCE_REPO}/{SOURCE_FILE}",
        "n_raw": len(raw),
        "n_duplicate": n_dup,
        "n_missing_problem_or_answer": n_missing,
        "n_prompt_too_long": n_long_prompt,
        "n_passed_all_filters": len(cands),
        "n_final": len(final),
        "seed": args.seed,
        "tokenizer": args.tokenizer,
        "max_prompt_tokens": args.max_prompt_tokens,
        "n_final_also_in_math_r1_2400": sum(x["in_math_r1_2400"] for x in final) if old_idx else None,
        "n_final_r1_solution_over_900_tokens": sum(t > 900 for t in r1),
        "r1_target_tokens_median": pct(r1, 0.5) if r1 else None,
        "r1_target_tokens_p90": pct(r1, 0.9) if r1 else None,
    }

    out_file = out_dir / f"math_unfiltered_{len(final)}.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for x in final:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (out_dir / "stats_grpo_unfiltered.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out_file}")

    if args.push:
        from datasets import Dataset

        Dataset.from_list(final).push_to_hub(args.push, split="train")
        print(f"Đã đẩy lên https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
