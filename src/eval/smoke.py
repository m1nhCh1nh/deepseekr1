"""Chạy thử nhanh (không ghi kết quả): kiểm tra mô hình sinh lời giải bình thường và đo tốc độ.

  python -m src.eval.smoke                                   # mô hình nền và R1
  python -m src.eval.smoke --model base --adapter <user>/<adapter>
  python -m src.eval.smoke --model base --adapter LeSinh666/r1-mini-grpo --adapter-subfolder final
  python -m src.eval.smoke --questions 1000                  # ước tính giờ chạy cho 1000 câu
"""
import argparse, gc, time

import torch

from src.eval.run import MODEL_BASE, MODEL_R1
from src.eval.generation import load_model, generate_batch
from src.eval.metrics import extract_answer, has_valid_format

PROBLEM = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and "
           "bakes muffins for her friends every day with four. She sells the remainder at the "
           "farmers' market daily for $2 per fresh duck egg. How much in dollars does she make "
           "every day at the farmers' market?")
BENCH_TOKENS = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="both")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--adapter-revision", default=None)
    ap.add_argument("--adapter-subfolder", default=None)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-seqs", type=int, default=32)
    ap.add_argument("--no-repeat-ngram", type=int, default=0, help="như src.eval.run (0 = tắt)")
    ap.add_argument("--questions", type=int, default=1000,
                    help="tổng số câu của lần chạy chính, để ước tính thời gian")
    args = ap.parse_args()
    names = {"base": [MODEL_BASE], "r1": [MODEL_R1], "both": [MODEL_BASE, MODEL_R1]}.get(args.model, [args.model])

    ok_all = True
    for name in names:
        print("=" * 80, f"\n{name}" + (f" + {args.adapter}" if args.adapter else ""), flush=True)
        model, tok = load_model(name, adapter=args.adapter, adapter_revision=args.adapter_revision,
                                adapter_subfolder=args.adapter_subfolder)

        torch.manual_seed(0)
        out = generate_batch(model, tok, [PROBLEM], n_samples=2, max_new_tokens=512,
                             no_repeat_ngram=args.no_repeat_ngram)[0]
        for i, (t, f, n) in enumerate(zip(out["texts"], out["finished"], out["n_tokens"])):
            print(f"--- mẫu {i+1}: {n} token | tự kết thúc={f} | format đúng={has_valid_format(t)} | "
                  f"đáp án trích được={extract_answer(t, f)!r} (đúng = 18)")
            print(t[:500].replace("\n", "\n    "), "...\n")
        # Lỗi cũ: mọi mẫu chỉ là '</answer>' + EOS, dài ~ 0-30 token.
        if all(n < 30 for n in out["n_tokens"]):
            ok_all = False
            print("!!! CẢNH BÁO: đầu ra quá ngắn - kiểm tra lại chat template/prompt")

        # Đo tốc độ với đúng cỡ lô của lần chạy chính.
        q = max(1, args.batch_seqs // args.n_samples)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        gens = generate_batch(model, tok, [PROBLEM] * q, n_samples=args.n_samples, max_new_tokens=BENCH_TOKENS,
                              no_repeat_ngram=args.no_repeat_ngram)
        dt = time.time() - t0
        steps = max(max(g["n_tokens"]) for g in gens) or 1
        n_tok = sum(sum(g["n_tokens"]) for g in gens)
        # Trường hợp xấu nhất: lô nào cũng chạy hết max_new_tokens.
        worst_hours = dt / steps * args.max_new_tokens * (args.questions / q) / 3600
        vram = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else "n/a"
        print(f"TỐC ĐỘ: lô {q} câu × {args.n_samples} mẫu, {n_tok / dt:.0f} token/giây, VRAM đỉnh {vram}")
        print(f"ƯỚC TÍNH: {args.questions} câu × {args.max_new_tokens} token mất tối đa khoảng "
              f"{worst_hours:.1f} giờ trên một GPU (giới hạn phiên Kaggle: 12 giờ)\n")

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nSMOKE TEST:", "OK" if ok_all else "CÓ VẤN ĐỀ")


if __name__ == "__main__":
    main()
