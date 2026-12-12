"""Chạy GRPO chính (GPU 0) và ablation (GPU 1) song song trong cùng một phiên Kaggle.

  python -m src.rl.launch_both                       # chạy thật
  python -m src.rl.launch_both --pilot               # chạy thử 20 bước cả hai
  python -m src.rl.launch_both --resume auto         # tiếp tục sau khi phiên bị ngắt
Notebook phải đợi tới khi cả hai kết thúc, vì Save Version sẽ dừng mọi tiến trình nền khi cell cuối xong.
"""
import argparse
import os
import subprocess
import sys
import time


def spawn(config, gpu, extra, log_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false")
    cmd = [sys.executable, "-u", "-m", "src.rl.train_grpo", "--config", config] + extra
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    f = open(log_path, "w", encoding="utf-8")
    print("[launch]", " ".join(cmd), f"(GPU {gpu}) -> {log_path}")
    try:
        return subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT), f
    except Exception as exc:
        f.write(f"[launch] KHÔNG THỂ KHỞI ĐỘNG process: {exc}\n")
        f.flush()
        f.close()
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-config", default="configs/e2_grpo.yaml")
    ap.add_argument("--abl-config", default="configs/e2_ablation.yaml")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--resume", default="none")
    ap.add_argument("--skip-ablation", action="store_true")
    a = ap.parse_args()

    extra = ["--resume", a.resume]
    pilot_ov = ["grpo.max_steps=20", "grpo.save_steps=10", "hub.repo=null"]
    jobs = []
    for name, cfg, gpu in [("main", a.main_config, 0), ("ablation", a.abl_config, 1)]:
        if name == "ablation" and a.skip_ablation:
            continue
        ov = []
        if a.pilot:
            ov = ["--override"] + pilot_ov + [f"run_name={name}_pilot"]
        p, f = spawn(cfg, gpu, extra + ov, f"outputs/logs/{name}{'_pilot' if a.pilot else ''}.log")
        jobs.append((name, p, f))

    codes = {}
    while len(codes) < len(jobs):
        for name, p, f in jobs:
            if name not in codes and p.poll() is not None:
                codes[name] = p.returncode
                f.close()
                print(f"[launch] {name} kết thúc, mã thoát {p.returncode}")
                if p.returncode != 0:
                    for other_name, other_p, other_f in jobs:
                        if other_name != name and other_name not in codes:
                            other_p.terminate()
                            other_f.close()
                            codes[other_name] = other_p.wait()
                            print(f"[launch] dừng {other_name}, mã thoát {codes[other_name]}")
                    sys.exit(1)
        time.sleep(30)
    sys.exit(
    0 if all(code == 0 for code in codes.values()) else 1
)


if __name__ == "__main__":
    main()
