"""Tổng hợp kết quả từ các file *__raw.jsonl: bảng số liệu + biểu đồ.

Chấm lại (rescore) từ chính các câu trả lời đã lưu nên không cần GPU, và các
kết quả cũ (vd Qwen chạy bằng bản code trước) cũng được chấm theo cùng một chuẩn.

Chạy:  python -m src.eval.analyze --limit 100
"""
import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval.metrics import score_question, clean_text, has_eos

DATASET_LABEL = {"gsm8k": "GSM8K", "math500": "MATH-500",
                 "math500_extended": "MATH-500 (ext)", "aime2024": "AIME 2024"}
MODEL_LABEL = {"Qwen/Qwen2.5-Math-1.5B": "Qwen2.5-Math-1.5B (base)",
               "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B": "DeepSeek-R1-Distill-1.5B",
               "grpo": "GRPO", "grpo_noformat": "GRPO (không format)", "sft": "SFT"}
COLORS = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#c53030"]


def load_rows(raw_path, limit):
    """Đọc jsonl, bỏ trùng question_id (lấy dòng cuối), giữ thứ tự gặp đầu tiên, lấy `limit` câu đầu."""
    order, by_id = [], {}
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = r["question_id"]
            if q not in by_id:
                order.append(q)
            by_id[q] = r
    rows = [by_id[q] for q in order]
    return rows[:limit] if limit else rows


CURRENT_PROMPTS = {"table1", "r1_boxed"}      # khớp PROMPT_SHARED / PROMPT_R1 trong generation.py


def usable(row):
    """Bỏ kết quả của các bản mã cũ: mô hình nền dùng prompt riêng, R1 dùng lời dẫn <answer>."""
    return "finished" in row and row.get("prompt_id") in CURRENT_PROMPTS


_tok_cache = {}
def count_tokens(model, texts, stored=None):
    """Số token thật của từng mẫu. Ưu tiên giá trị đã lưu; kết quả cũ thì đếm lại bằng tokenizer."""
    if stored is not None:
        return list(stored)
    if model not in _tok_cache:                  # chỉ thử tải tokenizer 1 lần cho mỗi model
        try:
            from transformers import AutoTokenizer
            _tok_cache[model] = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        except Exception:
            _tok_cache[model] = None
    tok = _tok_cache[model]
    if tok is None:
        return [max(1, len(t) // 3) for t in texts]      # ước lượng thô nếu không tải được tokenizer
    return [len(tok.encode(t, add_special_tokens=False)) for t in texts]


def rescore(row):
    raw_preds = row["predictions"]
    preds = [clean_text(p) for p in raw_preds]
    finished = row.get("finished")
    if finished is None:                                   # kết quả cũ: có EOS trong văn bản = đã tự dừng
        finished = [has_eos(p) for p in raw_preds]
    format_type = "boxed" if row.get("prompt_id") == "r1_boxed" else "tags"
    m = score_question(
        preds, row["gold_answer"], row["dataset"], finished=finished,
        format_type=format_type,
    )
    tokens = count_tokens(row["model"], preds, row.get("gen_tokens"))
    return {
        "n_correct": sum(m["sample_correctness"]),
        "n_samples": m["n_samples"],
        "pass1": m["pass@1"],
        "cons1": m["cons@k"].get("1", np.nan),
        "cons4": m["cons@k"].get("4", np.nan),
        "format": m["format_accuracy"],
        "trunc": m["truncation_rate"],
        "no_answer": m["no_answer_rate"],
        "reflect": m["avg_reflection_words"],
        "chars": m["avg_generation_chars"],
        "tokens": tokens,
        "avg_tokens": float(np.mean(tokens)),
        "correct": m["sample_correctness"],
        "finished": finished,
        "max_new_tokens": row.get("max_new_tokens", 1024),
    }


def bootstrap_ci(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(per_q):
    pass1 = [q["pass1"] for q in per_q]
    lo, hi = bootstrap_ci(pass1)
    fin_c = [c for q in per_q for c, f in zip(q["correct"], q["finished"]) if f]
    all_tokens = [t for q in per_q for t in q["tokens"]]
    return {
        "n_questions": len(per_q),
        "pass@1": float(np.mean(pass1)), "pass@1_ci_low": lo, "pass@1_ci_high": hi,
        "cons@1": float(np.nanmean([q["cons1"] for q in per_q])),
        "cons@4": float(np.nanmean([q["cons4"] for q in per_q])),
        "pass@1_finished_only": float(np.mean(fin_c)) if fin_c else np.nan,
        "format_accuracy": float(np.mean([q["format"] for q in per_q])),
        "truncation_rate": float(np.mean([q["trunc"] for q in per_q])),
        "no_answer_rate": float(np.mean([q["no_answer"] for q in per_q])),
        "avg_generation_tokens": float(np.mean(all_tokens)),
        "avg_generation_chars": float(np.mean([q["chars"] for q in per_q])),
        "avg_reflection_words": float(np.mean([q["reflect"] for q in per_q])),
    }


def _label(model):
    return MODEL_LABEL.get(model, model.split("/")[-1])


def _bar_labels(ax, bars, fmt="{:.3f}"):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2),
                        textcoords="offset points")


def _style(ax, title, ylabel=None, pct=False):
    ax.set_title(title, fontsize=11, weight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def make_figures(data, table, out):
    models = sorted({m for m, _ in data})
    datasets = [d for d in DATASET_LABEL if any(d == dd for _, dd in data)]
    color = {m: COLORS[i % len(COLORS)] for i, m in enumerate(models)}
    w = 0.8 / max(1, len(models))
    paths = []

    # Hình 1: độ chính xác (pass@1 kèm khoảng tin cậy 95%, cons@1, cons@4)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.8), squeeze=False)
    metric_keys = [("pass@1", "pass@1"), ("cons@1", "cons@1"), ("cons@4", "cons@4")]
    for ax, ds in zip(axes[0], datasets):
        for i, m in enumerate(models):
            if (m, ds) not in data:
                continue
            s = table.loc[(table.model == m) & (table.dataset == ds)].iloc[0]
            xs = np.arange(len(metric_keys)) + i * w - 0.4 + w / 2
            vals = [s[k] for k, _ in metric_keys]
            bars = ax.bar(xs, vals, w * 0.92, color=color[m], label=_label(m))
            ax.errorbar(xs[0], s["pass@1"],
                        yerr=[[s["pass@1"] - s["pass@1_ci_low"]], [s["pass@1_ci_high"] - s["pass@1"]]],
                        color="black", capsize=4, lw=1)
            _bar_labels(ax, bars[1:])
            ax.annotate(f"{s['pass@1']:.3f}", (xs[0], s["pass@1_ci_high"]), ha="center", va="bottom",
                        fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.set_xticks(range(len(metric_keys)))
        ax.set_xticklabels([n for _, n in metric_keys])
        ax.set_ylim(0, 1.08)
        n_q = int(table[table.dataset == ds].n_questions.min())
        _style(ax, f"{DATASET_LABEL[ds]} (n={n_q} câu)", "Độ chính xác")
    axes[0][0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Độ chính xác (thanh sai số = khoảng tin cậy bootstrap 95% của pass@1)", y=1.02)
    fig.tight_layout(); p = out / "fig1_accuracy.png"; fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Hình 2: format / bị cắt / reflection
    panels = [("format_accuracy", "Tỷ lệ đúng định dạng theo prompt", "{:.2f}", (0, 1.1)),
              ("truncation_rate", "Tỷ lệ mẫu bị cắt (hết token chưa dừng)", "{:.2f}", (0, 1.1)),
              ("avg_reflection_words", "Số từ 'reflection' trung bình / mẫu", "{:.1f}", None)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (key, title, fmt, ylim) in zip(axes, panels):
        for i, m in enumerate(models):
            vals = [table[(table.model == m) & (table.dataset == ds)][key].mean() for ds in datasets]
            xs = np.arange(len(datasets)) + i * w - 0.4 + w / 2
            _bar_labels(ax, ax.bar(xs, vals, w * 0.92, color=color[m], label=_label(m)), fmt)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels([DATASET_LABEL[d] for d in datasets])
        if ylim:
            ax.set_ylim(*ylim)
        _style(ax, title)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); p = out / "fig2_format_truncation_reflection.png"; fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Hình 3: phân bố độ dài sinh (token)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        series, labels, cols, limit = [], [], [], None
        for m in models:
            if (m, ds) in data:
                series.append([t for q in data[(m, ds)] for t in q["tokens"]])
                labels.append(_label(m).replace(" (base)", "\n(base)").replace("-Distill", "\n-Distill"))
                cols.append(color[m]); limit = data[(m, ds)][0]["max_new_tokens"]
        bp = ax.boxplot(series, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c); patch.set_alpha(0.65)
        if limit:
            ax.axhline(limit, ls="--", color="red", lw=1)
            ax.text(0.5, limit, f" max_new_tokens={limit}", color="red", fontsize=8, va="bottom")
        _style(ax, f"{DATASET_LABEL[ds]}: độ dài sinh", "Số token / mẫu")
    fig.tight_layout(); p = out / "fig3_length_tokens.png"; fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Hình 4: số mẫu đúng trên mỗi câu (0..n)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        n = max(q["n_samples"] for m in models if (m, ds) in data for q in data[(m, ds)])
        for i, m in enumerate(models):
            if (m, ds) not in data:
                continue
            counts = np.bincount([q["n_correct"] for q in data[(m, ds)]], minlength=n + 1)
            frac = counts / counts.sum()
            xs = np.arange(n + 1) + i * w - 0.4 + w / 2
            _bar_labels(ax, ax.bar(xs, frac, w * 0.92, color=color[m], label=_label(m)), "{:.2f}")
        ax.set_xticks(range(n + 1))
        ax.set_xlabel(f"Số mẫu đúng trong {n} mẫu của một câu")
        _style(ax, f"{DATASET_LABEL[ds]}: phân bố số mẫu đúng", "Tỷ lệ câu hỏi")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); p = out / "fig4_correct_distribution.png"; fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig); paths.append(p)

    # Hình 5: pass@1 tổng so với pass@1 chỉ tính mẫu tự kết thúc (không bị cắt)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for i, m in enumerate(models):
            if (m, ds) not in data:
                continue
            s = table[(table.model == m) & (table.dataset == ds)].iloc[0]
            xs = np.arange(2) + i * w - 0.4 + w / 2
            bars = ax.bar(xs, [s["pass@1"], s["pass@1_finished_only"]], w * 0.92, color=color[m], label=_label(m))
            _bar_labels(ax, bars)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Tất cả mẫu", "Chỉ mẫu tự kết thúc"])
        ax.set_ylim(0, 1.08)
        _style(ax, f"{DATASET_LABEL[ds]}: ảnh hưởng của việc bị cắt token", "pass@1")
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); p = out / "fig5_finished_vs_all.png"; fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig); paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e1")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N câu đầu mỗi dataset (cùng tập câu cho mọi mô hình)")
    args = ap.parse_args()
    res = Path(args.results)

    raws = sorted(res.glob("*__raw.jsonl"))
    if not raws:
        raise SystemExit(f"Không thấy file *__raw.jsonl trong {res}. Hãy chạy đánh giá trước.")

    data, rows_out = {}, []
    for raw in raws:
        rows = [r for r in load_rows(raw, args.limit) if usable(r)]
        if not rows:
            continue
        model, ds = rows[0]["model"], rows[0]["dataset"]
        per_q = [rescore(r) for r in rows]
        data[(model, ds)] = per_q
        rows_out.append({"model": model, "dataset": ds, **summarize(per_q)})

    table = pd.DataFrame(rows_out)
    table.to_csv(res / "summary_table.csv", index=False)
    figs = make_figures(data, table, res)

    show = table[["model", "dataset", "n_questions", "pass@1", "pass@1_ci_low", "pass@1_ci_high",
                  "cons@1", "cons@4", "pass@1_finished_only", "format_accuracy", "truncation_rate",
                  "avg_generation_tokens", "avg_reflection_words"]]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(show.round(3).to_string(index=False))
    short = table.groupby("dataset").n_questions.min()
    full = table.groupby("dataset").n_questions.max()
    if (short < full).any():
        print(f"\nLƯU Ý: các mô hình chưa chạy cùng số câu, đừng so sánh trực tiếp: "
              f"ít nhất {short.to_dict()}, nhiều nhất {full.to_dict()}")
    print(f"\nĐã lưu bảng: {res/'summary_table.csv'}")
    for p in figs:
        print("Đã lưu hình:", p)


if __name__ == "__main__":
    main()
