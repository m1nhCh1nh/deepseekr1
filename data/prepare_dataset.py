import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.prompt import build_completion, build_prompt  # noqa: E402

SOURCE_REPO = "rasbt/math_distill"
SOURCE_FILE = "data/deepseek-r1-math-train.json"
SOURCE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}/resolve/main/{SOURCE_FILE}"


def last_boxed(text: str):
    """Trả về nội dung của \\boxed{...} cuối cùng, có xử lý ngoặc lồng nhau."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i].strip()
    return None


def normalize(s: str) -> str:
    s = s.strip().strip("$").replace("\\!", "").replace("\\,", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    return s.rstrip(".")


def is_correct(pred: str, gold: str) -> bool:
    if normalize(pred) == normalize(gold):
        return True
    from math_verify import parse, verify

    try:
        g = parse(f"${gold}$", parsing_timeout=None)
        p = parse(f"${pred}$", parsing_timeout=None)
        return bool(g) and bool(p) and bool(verify(g, p, timeout_seconds=None))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=None, help="File JSON đã tải sẵn (bỏ trống thì tự tải)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Math-1.5B")
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--max_target_tokens", type=int, default=900)
    ap.add_argument("--max_total_tokens", type=int, default=1024)
    ap.add_argument("--max_wait", type=int, default=None,
                    help="Bỏ bài mà lời giải R1 có nhiều hơn số này từ 'wait' (mặc định: không lọc)")
    ap.add_argument("--name", default="math_r1",
                    help="Tên tập, dùng đặt tên file đầu ra (để không ghi đè tập math_r1 gốc)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--push", default=None, help="Tên repo dataset trên Hub, vd user/math-r1-2400")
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
    stats = {"source": f"{SOURCE_REPO}/{SOURCE_FILE}", "n_raw": len(raw)}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    seen, cands = set(), []
    n_dup = n_missing = n_long = n_wrong = n_wait = 0
    for i, ex in enumerate(raw):
        problem = (ex.get("problem") or "").strip()
        gold = (ex.get("gtruth_answer") or "").strip()
        thinking = (ex.get("message_thinking") or "").strip()
        content = ex.get("message_content") or ""
        if problem in seen:
            n_dup += 1
            continue
        seen.add(problem)
        r1_answer = last_boxed(content)
        if not problem or not gold or not thinking or not r1_answer:
            n_missing += 1
            continue
        prompt = build_prompt(problem)
        completion = build_completion(thinking, f"\\boxed{{{r1_answer}}}")
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        n_target = len(tok(completion, add_special_tokens=False)["input_ids"]) + 1  # +1 cho EOS
        if n_target > args.max_target_tokens or n_prompt + n_target > args.max_total_tokens:
            n_long += 1
            continue
        if not is_correct(r1_answer, gold):
            n_wrong += 1
            continue
        waits = len(re.findall(r"\bwait\b", completion, flags=re.I))
        if args.max_wait is not None and waits > args.max_wait:
            n_wait += 1
            continue
        cands.append(
            {
                "source_index": i,
                "problem": problem,
                "answer": gold,
                "prompt": prompt,
                "completion": completion,
                "r1_answer": r1_answer,
                "n_prompt_tokens": n_prompt,
                "n_target_tokens": n_target,
                **({"n_wait": waits} if args.max_wait is not None else {}),
            }
        )
        if (i + 1) % 2000 == 0:
            print(f"  đã duyệt {i + 1}/{len(raw)}, giữ {len(cands)}")

    random.Random(args.seed).shuffle(cands)
    final = cands[: args.n]
    if len(final) < args.n:
        print(f"CẢNH BÁO: chỉ có {len(final)} bài đạt điều kiện, ít hơn {args.n}")

    tgt = sorted(x["n_target_tokens"] for x in final)
    stats.update(
        {
            "n_duplicate": n_dup,
            "n_missing_field_or_boxed": n_missing,
            "n_too_long": n_long,
            "n_r1_wrong": n_wrong,
            **({"max_wait": args.max_wait, "n_too_many_wait": n_wait} if args.max_wait is not None else {}),
            "n_passed_all_filters": len(cands),
            "n_final": len(final),
            "seed": args.seed,
            "tokenizer": args.tokenizer,
            "max_target_tokens": args.max_target_tokens,
            "max_total_tokens": args.max_total_tokens,
            "target_tokens_mean": round(sum(tgt) / len(tgt), 1),
            "target_tokens_median": tgt[len(tgt) // 2],
            "target_tokens_max": tgt[-1],
        }
    )

    out_file = out_dir / f"{args.name}_{len(final)}.jsonl"
    stats_file = out_dir / ("stats.json" if args.name == "math_r1" else f"stats_{args.name}.json")
    with out_file.open("w", encoding="utf-8") as f:
        for x in final:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    stats_file.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out_file}")

    if args.push:
        from datasets import Dataset

        Dataset.from_list(final).push_to_hub(args.push, split="train")
        print(f"Đã đẩy lên https://huggingface.co/datasets/{args.push}")


if __name__ == "__main__":
    main()
