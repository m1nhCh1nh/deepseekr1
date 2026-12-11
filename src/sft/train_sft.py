"""E3: SFT bằng LoRA trên quỹ đạo suy luận của DeepSeek-R1.

Chạy:
  python src/sft/train_sft.py --config configs/sft.yaml
  python src/sft/train_sft.py --config configs/sft.yaml --max_samples 100 --epochs 1   # chạy thử
  python src/sft/train_sft.py --config configs/sft.yaml --hub_repo <user>/<ten-adapter>
  python src/sft/train_sft.py --config configs/sft_long.yaml --max_samples 8 --longest_first --epochs 1   # thử VRAM

Loss chỉ tính trên phần trả lời (think + answer), không tính trên prompt.
Kết quả ghi vào output_dir: adapter/, train_log.csv, run_info.json, preview.json.
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_config():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "sft.yaml"))
    for k, t in [("model_name", str), ("dataset", str), ("max_samples", int), ("max_len", int),
                 ("epochs", int), ("batch_size", int), ("grad_accum", int), ("lr", float),
                 ("output_dir", str), ("hub_repo", str), ("seed", int), ("n_preview", int)]:
        ap.add_argument(f"--{k}", type=t, default=None)
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--longest_first", action="store_true",
                    help="Xếp mẫu dài nhất lên đầu; dùng với --max_samples để thử VRAM ở trường hợp xấu nhất")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for k, v in vars(args).items():
        if k == "config":
            continue
        if k in ("gradient_checkpointing", "longest_first"):
            cfg[k] = cfg.get(k, False) or v
        elif v is not None:
            cfg[k] = v
    return cfg


def load_rows(name):
    path = Path(name) if Path(name).is_absolute() else ROOT / name
    if path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    from datasets import load_dataset

    return list(load_dataset(name, split="train"))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main():
    cfg = load_config()
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"]) if Path(cfg["output_dir"]).is_absolute() else ROOT / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps(cfg, indent=2))

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    rows = load_rows(cfg["dataset"])
    if cfg.get("longest_first"):
        rows = sorted(rows, key=lambda r: -(r.get("n_prompt_tokens", 0) + r.get("n_target_tokens", 0)))
    if cfg.get("max_samples"):
        rows = rows[: cfg["max_samples"]]
    max_len = cfg["max_len"]

    examples, n_truncated = [], 0
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p) + len(c) > max_len:
            n_truncated += 1
        examples.append({"input_ids": (p + c)[:max_len], "labels": ([-100] * len(p) + c)[:max_len]})
    print(f"{len(examples)} mẫu, {n_truncated} mẫu bị cắt ở {max_len} token")

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), m), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(examples, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate, generator=gen)

    use_amp = bool(cfg.get("fp16")) and device == "cuda"
    # Trọng số nền bị đóng băng nên nạp ở fp16 cho nhẹ (1.5B: 3 GB thay vì 6 GB); LoRA vẫn giữ fp32
    base_dtype = torch.float16 if use_amp else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=base_dtype)
    if cfg.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["target_modules"], task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # GradScaler cần tham số huấn luyện ở fp32
    model.print_trainable_parameters()
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    accum = cfg["grad_accum"]
    total_steps = math.ceil(len(loader) / accum) * cfg["epochs"]
    sched = get_cosine_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_path = out_dir / "train_log.csv"
    log_f = log_path.open("w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["step", "epoch", "loss", "lr", "elapsed_s"])

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    step, running, n_running = 0, 0.0, 0
    model.train()
    for epoch in range(cfg["epochs"]):
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss / accum).backward()
            running += loss.item()
            n_running += 1
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % cfg["log_every"] == 0 or step == total_steps:
                    avg = running / n_running
                    el = time.time() - t0
                    eta = el / step * (total_steps - step)
                    log.writerow([step, round(epoch + (i + 1) / len(loader), 3), round(avg, 4),
                                  sched.get_last_lr()[0], round(el, 1)])
                    log_f.flush()
                    print(f"bước {step}/{total_steps} | loss {avg:.4f} | {el / step:.1f}s/bước | còn ~{eta / 60:.0f} phút",
                          flush=True)
                    running, n_running = 0.0, 0
        # lưu adapter sau mỗi epoch để không mất trắng nếu phiên bị ngắt
        model.save_pretrained(out_dir / "adapter")
        tok.save_pretrained(out_dir / "adapter")
        if cfg.get("hub_repo"):
            model.push_to_hub(cfg["hub_repo"], commit_message=f"epoch {epoch + 1}")
            tok.push_to_hub(cfg["hub_repo"])
            print(f"Đã đẩy adapter (epoch {epoch + 1}) lên {cfg['hub_repo']}")
    log_f.close()
    train_s = time.time() - t0

    info = {
        "experiment": "e3_sft",
        "config": cfg,
        "commit": git_commit(),
        "n_samples": len(examples),
        "n_truncated": n_truncated,
        "optimizer_steps": step,
        "train_seconds": round(train_s, 1),
        "gpu_hours": round(train_s / 3600, 3),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        "base_dtype": str(base_dtype),
        "torch": torch.__version__,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Xong: {train_s / 60:.1f} phút, VRAM đỉnh {info['peak_vram_gb']} GB")

    # sinh thử vài câu để kiểm tra định dạng think/answer
    n_prev = cfg.get("n_preview") or 0
    if n_prev:
        model.eval()
        model.config.use_cache = True
        previews = []
        for r in rows[:n_prev]:
            enc = tok(r["prompt"], return_tensors="pt", add_special_tokens=False).to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model.generate(**enc, max_new_tokens=min(max_len, 1024), do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            previews.append({"problem": r["problem"], "gold": r["answer"], "response": text})
            print("-" * 60 + f"\n{r['problem'][:200]}\n>>> {text[-300:]}")
        (out_dir / "preview.json").write_text(json.dumps(previews, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
