from datasets import load_dataset

def load_gsm8k(limit=500):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.select(range(min(limit, len(ds))))
    rows = []
    for i, x in enumerate(ds):
        # GSM8K answer field includes explanation followed by #### final_number.
        answer = x["answer"].split("####")[-1].strip()
        rows.append({
            "id": f"gsm8k_test_{i}",
            "problem": x["question"],
            "answer": answer,
            "dataset": "gsm8k",
        })
    return rows

def load_math500(limit=None):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    rows = []
    for i, x in enumerate(ds):
        answer = x.get("answer") or ""
        if not answer and x.get("solution"):
            import re
            boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", x["solution"])
            answer = boxes[-1] if boxes else x["solution"]
        rows.append({
            "id": str(x.get("unique_id", f"math500_{i}")),
            "problem": x["problem"],
            "answer": str(answer),
            "dataset": "math500",
        })
    return rows

def load_aime2024(limit=30):
    # Dataset contains 30 questions from AIME I and AIME II 2024.
    ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    ds = ds.select(range(min(limit, len(ds))))
    rows = []
    for i, x in enumerate(ds):
        rows.append({
            "id": str(x.get("id", f"aime2024_{i}")),
            "problem": x["problem"],
            "answer": str(x["answer"]),
            "dataset": "aime2024",
        })
    return rows
