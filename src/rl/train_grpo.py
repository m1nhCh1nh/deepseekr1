"""E2: GRPO trên Qwen2.5-Math-1.5B (base) + LoRA, reward = accuracy + format.

Chạy (từ thư mục gốc repo, trên 1 GPU):
  python -m src.rl.train_grpo --config configs/e2_grpo.yaml
  python -m src.rl.train_grpo --config configs/e2_grpo.yaml \
      --override grpo.max_steps=20 grpo.save_steps=10 run_name=pilot hub.repo=null
  python -m src.rl.train_grpo --config configs/e2_grpo.yaml --resume auto   # sau khi phiên bị ngắt
"""
import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import traceback

import yaml


# ------------------------------------------------------------------ cấu hình
def _set_path(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_cfg(path, overrides):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set_path(cfg, k, yaml.safe_load(v))  # 20 -> int, null -> None, true -> bool
    if "output_dir" not in [o.split("=", 1)[0] for o in (overrides or [])]:
        cfg["output_dir"] = os.path.join("outputs", cfg["run_name"])
    return cfg


def validate_cfg(cfg, config_path):
    """Chặn nhầm config/dataset cho các lần chạy unfiltered."""
    name = os.path.basename(config_path)
    if "unfiltered" not in name:
        return

    data = cfg["data"]
    expected_repo = "m1nhch1nh/math-unfiltered-2400"
    if data.get("source") != "hub" or data.get("hub_repo") != expected_repo:
        raise ValueError(
            f"{name} phải dùng data.source=hub và data.hub_repo={expected_repo}; "
            f"hiện tại source={data.get('source')!r}, hub_repo={data.get('hub_repo')!r}"
        )
    if data.get("n_samples") != 2400:
        raise ValueError(f"{name} phải dùng n_samples=2400; hiện tại={data.get('n_samples')!r}")

    expected_format = name == "e2_grpo_unfiltered.yaml"
    if cfg["reward"].get("use_format_reward") is not expected_format:
        raise ValueError(
            f"{name} phải có use_format_reward={expected_format}; "
            f"hiện tại={cfg['reward'].get('use_format_reward')!r}"
        )
    print(
        f"[preflight] config={name} base={cfg['model']['name']} "
        f"dataset={data['hub_repo']} format_reward={expected_format}"
    )


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def save_run_config(cfg):
    import importlib.metadata as md

    vers = {}
    for p in ("torch", "transformers", "trl", "peft", "accelerate", "datasets", "math-verify"):
        try:
            vers[p] = md.version(p)
        except Exception:
            vers[p] = None
    os.makedirs(cfg["output_dir"], exist_ok=True)
    rec = {"config": cfg, "commit": git_hash(), "versions": vers, "python": platform.python_version()}
    with open(os.path.join(cfg["output_dir"], "run_config.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)


# ------------------------------------------------------------------ mô hình
def load_model(name, dtype_name):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, dtype_name)
    for key in ("torch_dtype", "dtype"):  # tên tham số đổi theo phiên bản transformers
        try:
            model = AutoModelForCausalLM.from_pretrained(name, attn_implementation="sdpa", **{key: dtype})
        except TypeError:
            continue
        if model.dtype == dtype:
            return model
    raise RuntimeError(f"Không nạp được {name} với dtype {dtype_name}")


def build_grpo_config(cfg, weights):
    import torch
    from trl import GRPOConfig

    g = cfg["grpo"]
    total = g["prompts_per_step"] * g["num_generations"]
    if total % g["per_device_bs"]:
        raise ValueError("prompts_per_step * num_generations phải chia hết cho per_device_bs")
    grad_accum = total // g["per_device_bs"]

    kw = dict(
        output_dir=cfg["output_dir"], run_name=cfg["run_name"], seed=cfg.get("seed", 42),
        learning_rate=g["learning_rate"], lr_scheduler_type=g.get("lr_scheduler", "constant_with_warmup"),
        warmup_steps=g.get("warmup_steps", 10), max_grad_norm=g.get("max_grad_norm", 1.0),
        per_device_train_batch_size=g["per_device_bs"], gradient_accumulation_steps=grad_accum,
        num_generations=g["num_generations"], max_prompt_length=g["max_prompt_length"],
        max_completion_length=g["max_completion_length"], temperature=g["temperature"],
        beta=g["beta"], max_steps=g["max_steps"],
        save_strategy="steps", save_steps=g["save_steps"], save_total_limit=None,
        logging_steps=g.get("logging_steps", 1), report_to="none",
        fp16=(cfg["model"]["dtype"] == "float16"), bf16=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        reward_weights=weights, remove_unused_columns=False,
    )
    sig = set(inspect.signature(GRPOConfig.__init__).parameters)
    required = {"reward_weights", "num_generations", "max_completion_length", "beta"}
    missing = required - sig
    if missing:
        raise RuntimeError(f"Phiên bản TRL quá cũ, thiếu tham số: {missing}. Hãy nâng cấp trl.")
    dropped = sorted(set(kw) - sig)
    if dropped:
        print(f"[config] TRL bản này không có các tham số (bỏ qua): {dropped}")
    kw = {k: v for k, v in kw.items() if k in sig}
    print(f"[config] mỗi bước: {g['prompts_per_step']} câu x G={g['num_generations']} = {total} phản hồi "
          f"= per_device_bs {g['per_device_bs']} x grad_accum {grad_accum}")
    return GRPOConfig(**kw)


# ------------------------------------------------------------------ resume
def find_resume(cfg, resume):
    if resume in (None, "none"):
        return None
    if resume != "auto":
        return resume
    from transformers.trainer_utils import get_last_checkpoint

    if os.path.isdir(cfg["output_dir"]):
        last = get_last_checkpoint(cfg["output_dir"])
        if last:
            print(f"[resume] dùng checkpoint ở đĩa: {last}")
            return last
    repo = cfg.get("hub", {}).get("repo")
    if repo:
        from huggingface_hub import HfApi, snapshot_download

        files = HfApi().list_repo_files(repo)
        steps = sorted({int(f.split("/")[0].split("-")[1]) for f in files
                        if f.startswith("checkpoint-") and "/" in f})
        if steps:
            name = f"checkpoint-{steps[-1]}"
            snapshot_download(repo, allow_patterns=[f"{name}/*"], local_dir=cfg["output_dir"])
            print(f"[resume] tải từ Hub: {name}")
            return os.path.join(cfg["output_dir"], name)
    print("[resume] không có checkpoint nào, chạy từ đầu")
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="khoá.lồng=giá_trị, ví dụ grpo.max_steps=20")
    ap.add_argument("--resume", default="none", help="none | auto | đường dẫn checkpoint")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.override)
    validate_cfg(cfg, a.config)

    import torch
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOTrainer

    from .callbacks import HubCheckpointCallback, JsonlLogCallback, StepTimerCallback
    from .data import load_train_set
    from .rewards import make_reward_funcs, set_format_strict_end

    token = os.environ.get("HF_TOKEN")
    hub = cfg.get("hub", {}) or {}
    repo = hub.get("repo")
    if repo and "YOUR_HF_USER" in repo:
        from huggingface_hub import HfApi
        repo = repo.replace("YOUR_HF_USER", HfApi(token=token).whoami()["name"])
        cfg["hub"]["repo"] = repo
    if repo and not token:
        raise RuntimeError("Chưa có HF_TOKEN trong biến môi trường (Kaggle Secrets).")

    save_run_config(cfg)
    set_format_strict_end(cfg["reward"].get("format_strict_end", False))
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_train_set(cfg, tok)
    funcs, weights = make_reward_funcs(
        cfg["reward"]["use_format_reward"],
        format_weight=cfg["reward"].get("format_weight"),
    )
    print(f"[reward] hàm={[f.__name__ for f in funcs]} trọng số={weights}")

    model = load_model(cfg["model"]["name"], cfg["model"]["dtype"])
    init_adapter = cfg["model"].get("init_adapter")
    if init_adapter:
        from peft import PeftModel

        rev = cfg["model"].get("init_adapter_revision")
        model = PeftModel.from_pretrained(model, init_adapter, revision=rev, is_trainable=True)
        model.enable_input_require_grads()
        peft_config = None
        print(f"[model] nạp tiếp LoRA khởi tạo từ {init_adapter} (revision={rev})")
    else:
        lc = cfg["lora"]
        peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                 target_modules="all-linear", task_type="CAUSAL_LM")

    callbacks = [JsonlLogCallback(cfg["output_dir"]),
                 StepTimerCallback(cfg["output_dir"], cfg["grpo"]["max_steps"])]
    if repo:
        callbacks.append(HubCheckpointCallback(repo, token, hub.get("private", True)))

    trainer = GRPOTrainer(model=model, reward_funcs=funcs, args=build_grpo_config(cfg, weights),
                          train_dataset=ds, processing_class=tok, peft_config=peft_config,
                          callbacks=callbacks)

    # fp16 + LoRA: tham số huấn luyện phải ở fp32 để GradScaler không báo lỗi
    if cfg["model"]["dtype"] == "float16":
        for p in trainer.model.parameters():
            if p.requires_grad and p.dtype == torch.float16:
                p.data = p.data.float()
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"[model] tham số huấn luyện: {trainable/1e6:.1f}M")

    trainer.train(resume_from_checkpoint=find_resume(cfg, a.resume))
    final = os.path.join(cfg["output_dir"], "final")
    trainer.save_model(final)
    if repo and callbacks and isinstance(callbacks[-1], HubCheckpointCallback):
        callbacks[-1]._upload(final, "final")
        callbacks[-1].on_train_end(trainer.args, trainer.state, None)
    print("[done] huấn luyện xong:", cfg["run_name"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[fatal] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
