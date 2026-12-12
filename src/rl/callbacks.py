"""Callback: log JSONL/CSV, đo giây/bước + VRAM, đẩy checkpoint lên Hugging Face Hub."""
import csv
import json
import os
import statistics
import time

from transformers import TrainerCallback


class JsonlLogCallback(TrainerCallback):
    """Ghi mọi dòng log của trainer ra train_log.jsonl; cuối huấn luyện xuất thêm train_log.csv."""

    def __init__(self, out_dir):
        self.path = os.path.join(out_dir, "train_log.jsonl")
        os.makedirs(out_dir, exist_ok=True)

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}, default=str) + "\n")

    def on_train_end(self, args, state, control, **kw):
        if not os.path.exists(self.path):
            return
        rows = [json.loads(l) for l in open(self.path) if l.strip()]
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(self.path.replace(".jsonl", ".csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


class StepTimerCallback(TrainerCallback):
    """Đo giây/bước, in ngay sau mỗi bước và ghi timing_steps.jsonl."""

    def __init__(self, out_dir, total_steps_planned=300):
        self.out_dir = out_dir
        self.total = total_steps_planned
        self.times = []
        self._t = None
        self.steps_path = os.path.join(out_dir, "timing_steps.jsonl")
        os.makedirs(out_dir, exist_ok=True)

    def on_step_begin(self, args, state, control, **kw):
        self._t = time.perf_counter()

    def on_step_end(self, args, state, control, **kw):
        if self._t is None:
            return
        elapsed = time.perf_counter() - self._t
        self._t = None
        self.times.append(elapsed)

        record = {
            "step": state.global_step,
            "seconds": round(elapsed, 3),
        }
        try:
            import torch

            if torch.cuda.is_available():
                record["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(0) / 1024**3, 2)
        except Exception as exc:  # noqa: BLE001
            record["vram_error"] = str(exc)

        with open(self.steps_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
        print("[timing]", json.dumps(record, default=str), flush=True)

    def on_train_end(self, args, state, control, **kw):
        if not self.times:
            return
        body = self.times[1:] or self.times  # bỏ bước đầu (khởi động)
        mean = statistics.mean(body)
        peak = None
        try:
            import torch

            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated(0) / 1024**3
        except Exception:  # noqa: BLE001
            pass
        summary = {
            "steps_measured": len(self.times),
            "sec_per_step_mean": round(mean, 1),
            "sec_per_step_median": round(statistics.median(body), 1),
            "peak_vram_gb": None if peak is None else round(peak, 2),
            "projected_hours_for_planned_steps": round(mean * self.total / 3600, 2),
            "planned_steps": self.total,
        }
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "timing_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("[timing summary]", json.dumps(summary), flush=True)


class HubCheckpointCallback(TrainerCallback):
    """Đẩy từng checkpoint (kèm optimizer để resume) lên Hub sau mỗi lần lưu.

    Lỗi mạng không làm hỏng huấn luyện: chỉ in cảnh báo, checkpoint vẫn nằm ở đĩa Kaggle.
    """

    def __init__(self, repo_id, token, private=True):
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)
        self.repo_id = repo_id
        self.api.create_repo(repo_id, private=private, exist_ok=True)
        self.futures = []

    def _upload(self, folder, path_in_repo):
        try:
            fut = self.api.upload_folder(repo_id=self.repo_id, folder_path=folder,
                                         path_in_repo=path_in_repo, run_as_future=True)
            self.futures.append(fut)
        except Exception as e:  # noqa: BLE001
            print(f"[hub] CẢNH BÁO upload {path_in_repo} lỗi: {e}")

    def on_save(self, args, state, control, **kw):
        name = f"checkpoint-{state.global_step}"
        path = os.path.join(args.output_dir, name)
        if os.path.isdir(path):
            self._upload(path, name)

    def on_train_end(self, args, state, control, **kw):
        for fname in ("train_log.jsonl", "train_log.csv", "run_config.json", "timing_summary.json"):
            p = os.path.join(args.output_dir, fname)
            if os.path.exists(p):
                try:
                    self.api.upload_file(path_or_fileobj=p, path_in_repo=f"logs/{fname}",
                                         repo_id=self.repo_id)
                except Exception as e:  # noqa: BLE001
                    print(f"[hub] CẢNH BÁO upload {fname} lỗi: {e}")
        for f in self.futures:
            try:
                f.result(timeout=900)
            except Exception as e:  # noqa: BLE001
                print(f"[hub] CẢNH BÁO một lần upload chưa xong: {e}")
