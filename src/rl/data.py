"""Nạp tập huấn luyện cho GRPO: cột `prompt` (đã gắn template) và cột `answer` (đáp án chuẩn).

Tập thật của nhóm: m1nhch1nh/math-r1-2400, cột: `prompt` (ĐÃ áp template, dùng nguyên, không bọc lại),
`answer` (đáp án MATH), `completion` (lời giải R1, CHỈ E3 dùng, E2 tuyệt đối không đụng tới).
Tập dữ liệu khác: cần cột `problem` và `answer`, template sẽ được gắn ở đây.
Nếu tên cột khác, đặt data.problem_col / data.answer_col trong config. Nếu không có cột
đáp án nhưng có cột lời giải chứa \\boxed{}, đáp án được lấy từ boxed.
Phương án dự phòng (Mục 7 kế hoạch): data.source = gsm8k -> 2.400 bài đầu của GSM8K train.
"""
from .answer_utils import last_boxed
from .prompt import build_prompt

PROBLEM_CANDIDATES = ["problem", "question", "prompt", "instruction"]
ANSWER_CANDIDATES = ["answer", "final_answer", "gold", "expected_answer", "ground_truth"]
SOLUTION_CANDIDATES = ["solution", "gold_solution"]


def _pick(cols, explicit, candidates, what):
    if explicit:
        if explicit not in cols:
            raise KeyError(f"Cột {what} '{explicit}' không có. Các cột hiện có: {cols}")
        return explicit
    for c in candidates:
        if c in cols:
            return c
    return None


def convert_row(ex, pcol, acol, scol, templated):
    """Chuyển 1 dòng thô thành {'prompt'|'problem', 'answer'}. templated=True: ex[pcol] đã là prompt hoàn chỉnh."""
    gold = ex[acol] if acol else last_boxed(str(ex[scol]))
    out = {"answer": "" if gold is None else str(gold).strip()}
    out["prompt" if templated else "problem"] = str(ex[pcol])
    return out


def _from_hub(dcfg):
    from datasets import load_dataset

    ds = load_dataset(dcfg["hub_repo"], split=dcfg.get("split", "train"))
    cols = ds.column_names
    # Có cột `prompt` mà không chỉ định problem_col -> dataset đã áp template, dùng nguyên
    templated = "prompt" in cols and not dcfg.get("problem_col")
    pcol = "prompt" if templated else _pick(cols, dcfg.get("problem_col"), PROBLEM_CANDIDATES, "đề bài")
    acol = _pick(cols, dcfg.get("answer_col"), ANSWER_CANDIDATES, "đáp án")
    scol = _pick(cols, None, SOLUTION_CANDIDATES, "lời giải")
    if pcol is None or (acol is None and scol is None):
        raise KeyError(f"Không nhận ra cột đề/đáp án. Các cột hiện có: {cols}. "
                       f"Đặt data.problem_col và data.answer_col trong config.")

    return ds.map(lambda ex: convert_row(ex, pcol, acol, scol, templated), remove_columns=cols)


def _from_gsm8k():
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="train")

    def conv(ex):
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        return {"problem": ex["question"], "answer": gold}

    return ds.map(conv, remove_columns=ds.column_names)


def load_train_set(cfg, tokenizer=None):
    dcfg = cfg["data"]
    seed = cfg.get("seed", 42)
    ds = _from_gsm8k() if dcfg["source"] == "gsm8k" else _from_hub(dcfg)
    ds = ds.filter(lambda ex: len(ex["answer"]) > 0)
    ds = ds.shuffle(seed=seed)

    if "prompt" not in ds.column_names:  # dataset chỉ có đề bài thô (vd. dự phòng GSM8K)
        ds = ds.map(lambda ex: {"prompt": build_prompt(ex["problem"])})
    max_tok = dcfg.get("max_prompt_tokens")
    if tokenizer is not None and max_tok:
        ds = ds.filter(lambda ex: len(tokenizer(ex["prompt"])["input_ids"]) <= max_tok)

    n = dcfg.get("n_samples")
    if n:
        if len(ds) < n:
            print(f"[data] CẢNH BÁO: chỉ có {len(ds)} bài < {n} yêu cầu")
        ds = ds.select(range(min(n, len(ds))))
    print(f"[data] nguồn={dcfg['source']} | {len(ds)} bài | ví dụ đáp án: {ds[0]['answer']!r}")
    print("[data] prompt mẫu (kiểm tra bằng mắt: template chỉ xuất hiện MỘT lần):\n" + ds[0]["prompt"])
    assert ds[0]["prompt"].count("<think>") <= 2, "Template có vẻ bị bọc hai lần"
    return ds.select_columns(["prompt", "answer"])
