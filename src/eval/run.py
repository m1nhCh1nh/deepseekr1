"""Chạy đánh giá cho một hoặc nhiều mô hình.

Ví dụ:
  python -m src.eval.run --model base                      # mô hình nền
  python -m src.eval.run --model r1                        # R1-Distill (tham chiếu)
  python -m src.eval.run --model base --adapter <user>/<adapter> --tag sft     # SFT
  python -m src.eval.run --model base --adapter LeSinh666/r1-mini-grpo --adapter-subfolder final \\
         --tag grpo --out results/e2                       # GRPO (adapter nằm trong thư mục con)
  python -m src.eval.run --mode extended --model both      # 100 bài MATH-500 + AIME, k=16, 2048 token
  python -m src.eval.run --model base --adapter <user>/<adapter> --tag sft_norepeat \\
         --no-repeat-ngram 20 --out results_norepeat/e3    # bật chặn vòng lặp (thư mục kết quả riêng)

Mỗi câu được ghi ngay vào <out>/<nhãn>__<dataset>__raw.jsonl. Chạy lại cùng lệnh thì các
câu đã xong được bỏ qua. Thêm --hub-results <user>/<repo> để sao lưu file kết quả lên
Hugging Face Hub (cần HF_TOKEN) và tự tải về khi chạy lại ở phiên Kaggle khác.
"""
import argparse, gc, hashlib, json, os, shutil, time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.eval.data import load_gsm8k, load_math500, load_aime2024
from src.eval.generation import load_model, generate_batch, prompt_id
from src.eval.metrics import score_question, extract_answer, aggregate  # noqa: F401 (aggregate re-export)

MODEL_BASE = "Qwen/Qwen2.5-Math-1.5B"
MODEL_R1 = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SYNC_EVERY_SECONDS = 600


def read_done(path):
    """question_id -> row. Dòng trùng id: lấy dòng cuối."""
    done = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    done[row["question_id"]] = row
                except Exception:
                    continue
    return done


def append_jsonl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def is_stale(row, pid, n_samples, max_new_tokens, no_repeat_ngram=0):
    """Dòng kết quả không dùng lại được: sinh bằng prompt cũ hoặc cấu hình khác."""
    if "finished" not in row:                      # bản rất cũ (R1 không qua chat template)
        return True
    if row.get("prompt_id", "r1_chat" if "deepseek" in row.get("model", "").lower() else None) != pid:
        return True                                # prompt cũ: mô hình nền (prompt riêng), R1 (lời dẫn <answer>)
    if (row.get("no_repeat_ngram") or 0) != (no_repeat_ngram or 0):
        return True                                # cách giải mã khác (có/không chặn vòng lặp)
    return row.get("n_samples") != n_samples or row.get("max_new_tokens") != max_new_tokens


class HubSync:
    """Sao lưu file kết quả lên một dataset repo (riêng tư) trên Hugging Face Hub."""

    def __init__(self, repo):
        from huggingface_hub import HfApi
        self.repo, self.api, self.last = repo, HfApi(), 0.0
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)

    def pull(self, path):
        """Tải bản trên Hub về nếu nó có nhiều dòng hơn bản cục bộ."""
        try:
            from huggingface_hub import hf_hub_download
            remote = hf_hub_download(self.repo, path.name, repo_type="dataset", force_download=True)
        except Exception:
            return
        n_remote = sum(1 for _ in open(remote, encoding="utf-8"))
        n_local = sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0
        if n_remote > n_local:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(remote, path)
            print(f"Đã tải {path.name} từ Hub ({n_remote} dòng) để chạy tiếp", flush=True)

    def push(self, path, force=False):
        if not path.exists() or (not force and time.time() - self.last < SYNC_EVERY_SECONDS):
            return
        try:
            self.api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name,
                                 repo_id=self.repo, repo_type="dataset")
            self.last = time.time()
        except Exception as e:                     # mất mạng không được làm hỏng lần chạy
            print(f"CẢNH BÁO: không đẩy được {path.name} lên Hub: {e}", flush=True)


def _generate_safe(model, tokenizer, problems, **kw):
    """Hết VRAM thì chia đôi lô và thử lại."""
    try:
        return generate_batch(model, tokenizer, problems, **kw)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(problems) == 1:
            raise
        mid = len(problems) // 2
        print(f"Hết VRAM với lô {len(problems)} câu, chia đôi", flush=True)
        return (_generate_safe(model, tokenizer, problems[:mid], **kw)
                + _generate_safe(model, tokenizer, problems[mid:], **kw))


def evaluate_dataset(model, tokenizer, model_name, rows, dataset_name,
                     n_samples, max_new_tokens, output_dir, temperature=0.6,
                     top_p=0.95, seed=42, batch_seqs=32, meta=None, hub=None, no_repeat_ngram=0):
    """`model_name` là nhãn ghi vào kết quả (tên mô hình, hoặc tag như 'sft')."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / f"{model_name.replace('/', '__')}__{dataset_name}__raw.jsonl"
    if hub:
        hub.pull(raw_path)
    pid = prompt_id(tokenizer)
    done = {q: r for q, r in read_done(raw_path).items()
            if not is_stale(r, pid, n_samples, max_new_tokens, no_repeat_ngram)}

    todo = [r for r in rows if r["id"] not in done]
    running = [done[r["id"]]["metrics"]["pass@1"] for r in rows if r["id"] in done]
    q_per_batch = max(1, batch_seqs // n_samples)
    pbar = tqdm(total=len(rows), initial=len(rows) - len(todo),
                desc=f"{model_name.split('/')[-1]} / {dataset_name}", mininterval=10)

    for start in range(0, len(todo), q_per_batch):
        batch = todo[start:start + q_per_batch]
        # Seed theo câu đầu của lô => tái lập được khi chạy lại với cùng tập câu còn thiếu.
        stable_hash = int(hashlib.sha256(str(batch[0]["id"]).encode("utf-8")).hexdigest()[:8], 16)
        batch_seed = seed + (stable_hash % 1_000_000)
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)

        started = time.time()
        gens = _generate_safe(model, tokenizer, [r["problem"] for r in batch],
                              n_samples=n_samples, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_p=top_p,
                              no_repeat_ngram=no_repeat_ngram)
        per_q_seconds = (time.time() - started) / len(batch)

        for row, gen in zip(batch, gens):
            predictions, finished, n_tokens = gen["texts"], gen["finished"], gen["n_tokens"]
            format_type = "boxed" if pid == "r1_boxed" else "tags"
            metrics = score_question(
                predictions, row["answer"], dataset_name, finished=finished,
                format_type=format_type,
            )

            # Chế độ extended: chấm lại các mẫu 2048 token sau khi cắt ở 256/512/1024/2048.
            length_analysis = {}
            if max_new_tokens >= 2048:
                for limit in (256, 512, 1024, 2048):
                    truncated = [
                        tokenizer.decode(tokenizer.encode(p, add_special_tokens=False)[:limit],
                                         skip_special_tokens=False)
                        for p in predictions
                    ]
                    length_analysis[str(limit)] = score_question(
                        truncated, row["answer"], dataset_name, format_type=format_type,
                    )

            append_jsonl(raw_path, {          # ghi ngay => bị ngắt thì chạy lại sẽ tiếp tục
                "model": model_name,
                **(meta or {}),
                "prompt_id": pid,
                "dataset": dataset_name,
                "question_id": row["id"],
                "problem": row["problem"],
                "gold_answer": row["answer"],
                "predictions": predictions,
                "finished": finished,                 # False = hết max_new_tokens mà chưa tự dừng
                "gen_tokens": n_tokens,
                "extracted_answers": [extract_answer(p, f) for p, f in zip(predictions, finished)],
                "avg_generation_tokens": sum(n_tokens) / len(n_tokens),
                "length_analysis": length_analysis,
                "metrics": metrics,
                "n_samples": n_samples,
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_new_tokens,
                "no_repeat_ngram": no_repeat_ngram,   # 0 = không chặn vòng lặp
                "seed": batch_seed,
                "batch_questions": len(batch),
                "elapsed_seconds": round(per_q_seconds, 3),
            })
            running.append(metrics["pass@1"])
        pbar.update(len(batch))
        pbar.set_postfix(pass1=f"{sum(running)/len(running):.3f}", s_per_q=f"{per_q_seconds:.1f}")
        if hub:
            hub.push(raw_path)
    pbar.close()
    if hub:
        hub.push(raw_path, force=True)
    return raw_path


def run_one_model(model_name, mode, out_dir, seed, limit=None, n_samples=4, max_new_tokens=1024,
                  adapter=None, adapter_revision=None, tag=None, batch_seqs=32, hub=None,
                  adapter_subfolder=None, no_repeat_ngram=0, datasets=None):
    label = tag or model_name
    where = f" + adapter {adapter}" + (f"/{adapter_subfolder}" if adapter_subfolder else "") if adapter else ""
    print(f"\nLoading model: {model_name}{where}", flush=True)
    model, tokenizer = load_model(model_name, adapter=adapter, adapter_revision=adapter_revision,
                                  adapter_subfolder=adapter_subfolder)
    meta = {"base_model": model_name, "adapter": adapter, "adapter_revision": adapter_revision,
            "adapter_subfolder": adapter_subfolder}
    if mode == "main":
        tasks = [
            ("gsm8k", load_gsm8k(limit or 500), n_samples, max_new_tokens),
            ("math500", load_math500(limit), n_samples, max_new_tokens),
        ]
    elif mode == "extended":
        tasks = [
            ("math500_extended", load_math500(limit or 100), 16, 2048),
            ("aime2024", load_aime2024(30), 16, 2048),
        ]
    else:
        raise ValueError("mode must be main or extended")
    if datasets:
        unknown = set(datasets) - {t[0] for t in tasks}
        if unknown:
            raise ValueError(f"--datasets không hợp lệ: {sorted(unknown)}")
        tasks = [t for t in tasks if t[0] in datasets]

    for ds_name, rows, n, max_tokens in tasks:
        evaluate_dataset(model, tokenizer, label, rows, ds_name, n, max_tokens,
                         out_dir, temperature=0.6, top_p=0.95, seed=seed,
                         batch_seqs=batch_seqs, meta=meta, hub=hub,
                         no_repeat_ngram=no_repeat_ngram)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "extended"], default="main")
    parser.add_argument("--model", default="both",
                        help="base | r1 | both | tên mô hình trên Hub")
    parser.add_argument("--adapter", default=None, help="adapter LoRA trên Hub hoặc thư mục cục bộ")
    parser.add_argument("--adapter-revision", default=None, help="commit của adapter (vd bản epoch 1)")
    parser.add_argument("--adapter-subfolder", default=None,
                        help="thư mục con chứa adapter trong repo (vd final, checkpoint-100)")
    parser.add_argument("--tag", default=None, help="nhãn ghi vào kết quả, vd sft, grpo, grpo_noformat")
    parser.add_argument("--out", default="results/e1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="số câu mỗi dataset (vd 100)")
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-seqs", type=int, default=32,
                        help="số chuỗi sinh cùng lúc (= số câu mỗi lô × số mẫu). Giảm nếu hết VRAM")
    parser.add_argument("--no-repeat-ngram", type=int, default=0,
                        help="chặn vòng lặp: không cho một đoạn N token sinh ra lặp lần thứ ba "
                             "(0 = tắt; khuyến nghị 20). Ghi vào thư mục --out riêng")
    parser.add_argument("--datasets", default=None,
                        help="chỉ chạy các bộ này, cách nhau bằng dấu phẩy (vd math500). Mặc định: tất cả")
    parser.add_argument("--hub-results", default=None,
                        help="dataset repo trên Hub để sao lưu kết quả, vd <user>/r1-repro-results")
    args = parser.parse_args()

    names = {"base": [MODEL_BASE], "r1": [MODEL_R1], "both": [MODEL_BASE, MODEL_R1]}
    models = names.get(args.model, [args.model])
    if args.adapter and (len(models) != 1 or not args.tag):
        parser.error("--adapter cần đi với một mô hình (vd --model base) và --tag")

    hub = HubSync(args.hub_results) if args.hub_results and os.environ.get("HF_TOKEN") else None
    if args.hub_results and hub is None:
        print("CẢNH BÁO: thiếu HF_TOKEN nên không sao lưu lên Hub", flush=True)

    for model_name in models:
        run_one_model(model_name, args.mode, args.out, args.seed,
                      args.limit, args.n_samples, args.max_new_tokens,
                      adapter=args.adapter, adapter_revision=args.adapter_revision,
                      tag=args.tag, batch_seqs=args.batch_seqs, hub=hub,
                      adapter_subfolder=args.adapter_subfolder,
                      no_repeat_ngram=args.no_repeat_ngram,
                      datasets=args.datasets.split(",") if args.datasets else None)


if __name__ == "__main__":
    main()
