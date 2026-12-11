import json

from src.analysis.analyze import collect_results


def _write_result(path, model, tag):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "model": model,
        "dataset": "gsm8k",
        "question_id": f"{tag}_question_0",
        "gold_answer": "42",
        "predictions": ["<think>compute</think><answer>42</answer>"] * 4,
        "finished": [True] * 4,
        "gen_tokens": [5] * 4,
        "prompt_id": "table1",
        "max_new_tokens": 1024,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_collect_results_combines_experiment_directories(tmp_path):
    _write_result(
        tmp_path / "e1" / "base__gsm8k__raw.jsonl",
        "Qwen/Qwen2.5-Math-1.5B",
        "base",
    )
    _write_result(
        tmp_path / "e3" / "sft__gsm8k__raw.jsonl",
        "sft",
        "sft",
    )

    data, table = collect_results(tmp_path)

    assert set(data) == {
        ("Qwen/Qwen2.5-Math-1.5B", "gsm8k"),
        ("sft", "gsm8k"),
    }
    assert table["n_questions"].tolist() == [1, 1]


def test_old_r1_prompt_results_are_not_usable():
    from src.eval.analyze import usable
    base = {"model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "finished": [True]}
    assert not usable(base)                                   # chưa ghi prompt_id (lời dẫn <answer>)
    assert not usable({**base, "prompt_id": "r1_chat"})
    assert usable({**base, "prompt_id": "r1_boxed"})
    assert usable({"model": "sft", "finished": [True], "prompt_id": "table1"})
