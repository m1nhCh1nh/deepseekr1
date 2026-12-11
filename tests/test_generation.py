"""Kiểm tra logic prompt / gom lô / cắt EOS bằng model giả (không cần tải model thật)."""
import torch
from src.eval import generation as g
from src.eval.run import is_stale
from src.prompt import build_prompt


class FakeTok:
    eos_token_id = 9
    pad_token_id = 9
    eos_token = "<eos>"
    padding_side = "right"
    def __init__(self, name): self.name_or_path = name
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "<U>" + msgs[0]["content"] + "<A><think>\n"
    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=True):
        self.last_prompts, self.last_add = texts, add_special_tokens
        n = len(texts)
        return {"input_ids": torch.tensor([[1, 2, 3]] * n), "attention_mask": torch.ones(n, 3, dtype=torch.long)}
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{i}" for i in ids)


class FakeEmbed:
    weight = torch.zeros(1)

class FakeModel:
    generation_config = type("C", (), {"eos_token_id": [9, 10]})()
    def get_input_embeddings(self): return FakeEmbed()
    def generate(self, input_ids, **kw):
        # hàng chẵn: tự kết thúc rồi đệm EOS; hàng lẻ: chạy hết token. Token đầu = chỉ số hàng + 20.
        rows = [[20 + i, 6, 9, 9, 9, 9] if i % 2 == 0 else [20 + i, 6, 7, 8, 7, 8]
                for i in range(input_ids.shape[0])]
        return torch.cat([input_ids, torch.tensor(rows)], dim=1)


def test_r1_uses_chat_template_and_cleans():
    tok = FakeTok("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    out = g.generate_samples(FakeModel(), tok, "1+1?", n_samples=2, max_new_tokens=6)
    assert tok.last_prompts[0].endswith("<A><think>\n") and tok.last_add is False
    assert out["finished"] == [True, False]
    assert out["n_tokens"] == [2, 6]
    assert out["texts"][0] == "<think>\nt20 t6"          # không còn EOS/đệm
    assert out["texts"][1].startswith("<think>\n")
    assert g.prompt_id(tok) == "r1_boxed"
    # Lời dẫn của R1 yêu cầu \\boxed{}, không nhắc tới thẻ <answer> (dễ làm R1 đóng nhầm thẻ).
    assert "\\boxed{}" in tok.last_prompts[0] and "<answer>" not in tok.last_prompts[0]
    assert tok.last_prompts[0].startswith("<U>1+1?\n")


def test_base_model_uses_shared_prompt():
    tok = FakeTok("Qwen/Qwen2.5-Math-1.5B")
    out = g.generate_samples(FakeModel(), tok, "1+1?", n_samples=2, max_new_tokens=6)
    assert tok.last_prompts == [build_prompt("1+1?")] and tok.last_add is True
    assert tok.padding_side == "left"
    assert out["texts"][0] == "t20 t6"
    assert g.prompt_id(tok) == "table1"


def test_batch_keeps_question_order():
    tok = FakeTok("Qwen/Qwen2.5-Math-1.5B")
    outs = g.generate_batch(FakeModel(), tok, ["a", "b", "c"], n_samples=2, max_new_tokens=6)
    assert len(outs) == 3 and tok.last_prompts == [build_prompt(p) for p in "abc"]
    # đề thứ q nhận đúng hàng 2q và 2q+1
    assert [o["texts"][0].split()[0] for o in outs] == ["t20", "t22", "t24"]
    assert [o["texts"][1].split()[0] for o in outs] == ["t21", "t23", "t25"]
    assert all(o["finished"] == [True, False] for o in outs)


def test_stale_rows_are_redone():
    new = {"model": "Qwen/Qwen2.5-Math-1.5B", "finished": [True], "prompt_id": "table1",
           "n_samples": 4, "max_new_tokens": 1024}
    assert not is_stale(new, "table1", 4, 1024)
    assert is_stale({**new, "n_samples": 2}, "table1", 4, 1024)             # khác cấu hình
    old_base = {k: v for k, v in new.items() if k != "prompt_id"}           # mô hình nền, prompt cũ
    assert is_stale(old_base, "table1", 4, 1024)
    old_r1 = {**old_base, "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"}
    assert is_stale(old_r1, "r1_boxed", 4, 1024)                            # R1 lời dẫn <answer> (chưa ghi prompt_id)
    assert is_stale({**old_r1, "prompt_id": "r1_chat"}, "r1_boxed", 4, 1024)   # R1 lời dẫn <answer>
    assert not is_stale({**old_r1, "prompt_id": "r1_boxed"}, "r1_boxed", 4, 1024)
    assert is_stale({"model": old_r1["model"]}, "r1_boxed", 4, 1024)        # R1 bản rất cũ


def test_adapter_subfolder_is_passed_to_peft(monkeypatch):
    import sys, types
    calls = {}

    class FakePeft:
        @staticmethod
        def from_pretrained(model, adapter, **kw):
            calls["adapter"], calls["kw"] = adapter, kw
            return types.SimpleNamespace(merge_and_unload=lambda: model)

    class FakeLM:
        def eval(self): return self

    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=FakePeft))
    monkeypatch.setattr(g.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **k: FakeTok("x")))
    monkeypatch.setattr(g.AutoModelForCausalLM, "from_pretrained", staticmethod(lambda *a, **k: FakeLM()))

    g.load_model("Qwen/Qwen2.5-Math-1.5B", adapter="user/grpo", adapter_subfolder="final")
    assert calls == {"adapter": "user/grpo", "kw": {"subfolder": "final"}}
    g.load_model("Qwen/Qwen2.5-Math-1.5B", adapter="user/sft", adapter_revision="abc")
    assert calls == {"adapter": "user/sft", "kw": {"revision": "abc"}}


# ---------- LoopBreaker (chặn vòng lặp khi sinh) ----------

def _run_breaker(prompt, generated, n, eos_ids=(), vocab=12):
    """Đưa từng token vào như generate() làm; trả về danh sách token bị cấm ở mỗi bước."""
    lb = g.LoopBreaker(n, len(prompt), eos_ids)
    banned_per_step = []
    for step in range(len(generated) + 1):
        ids = torch.tensor([prompt + generated[:step]])
        scores = lb(ids, torch.zeros(1, vocab))
        banned_per_step.append(sorted(torch.nonzero(torch.isinf(scores[0])).flatten().tolist()))
    return banned_per_step, lb


def test_loop_breaker_allows_second_occurrence_blocks_third():
    # Đoạn (1, 2, 3) với n=3: lần 1 và lần 2 được phép, lần 3 bị cấm ở token cuối.
    gen = [1, 2, 3, 1, 2, 3, 1, 2]
    banned, lb = _run_breaker([7, 7], gen, n=3)
    assert banned[5] == []            # sau "1 2 3 1 2": token 3 mới xuất hiện 1 lần sau (1, 2)
    assert banned[8] == [3]           # sau "... 1 2 3 1 2": (1, 2, 3) đã có 2 lần => cấm 3
    assert lb.n_blocked >= 1


def test_loop_breaker_ignores_prompt_tokens():
    # Đề bài chứa sẵn (1, 2, 3) hai lần; phần sinh ra vẫn được viết (1, 2, 3) hai lần nữa.
    banned, _ = _run_breaker([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2], n=3)
    assert all(b == [] for b in banned)


def test_loop_breaker_matches_naive_counting():
    import random
    rnd = random.Random(0)
    for _ in range(30):
        n = rnd.choice([2, 3, 4])
        gen = [rnd.randrange(3) for _ in range(40)]
        banned, _ = _run_breaker([5], gen, n=n)
        for step in range(len(gen) + 1):
            seq = gen[:step]
            expect = []
            if len(seq) >= n - 1:
                prefix = seq[len(seq) - (n - 1):]
                for t in range(12):
                    cand = prefix + [t]
                    count = sum(seq[i:i + n] == cand for i in range(len(seq) - n + 1))
                    if count >= g.LOOP_MAX_OCCURRENCES:
                        expect.append(t)
            assert banned[step] == expect, (n, step)


def test_loop_breaker_leaves_finished_rows_alone():
    # Sau EOS (9), hàng chỉ còn token đệm lặp lại; không được cấm gì nữa, và không bao giờ cấm EOS.
    banned, _ = _run_breaker([5], [1, 2, 9, 9, 9, 9, 9, 9], n=2, eos_ids=[9])
    assert all(b == [] for b in banned)


def test_generate_batch_passes_loop_breaker_only_when_enabled():
    seen = {}

    class Spy(FakeModel):
        def generate(self, input_ids, **kw):
            seen["lp"] = kw.get("logits_processor")
            return super().generate(input_ids, **kw)

    tok = FakeTok("Qwen/Qwen2.5-Math-1.5B")
    g.generate_batch(Spy(), tok, ["a"], n_samples=2, max_new_tokens=6)
    assert seen["lp"] is None
    g.generate_batch(Spy(), tok, ["a"], n_samples=2, max_new_tokens=6, no_repeat_ngram=20)
    assert isinstance(seen["lp"][0], g.LoopBreaker) and seen["lp"][0].n == 20 and seen["lp"][0].prompt_len == 3


def test_is_stale_separates_decoding_configs():
    row = {"finished": [True], "prompt_id": "table1", "n_samples": 4, "max_new_tokens": 1024}
    assert not is_stale(row, "table1", 4, 1024)                    # kết quả cũ không có trường này = tắt
    assert is_stale(row, "table1", 4, 1024, no_repeat_ngram=20)
    row["no_repeat_ngram"] = 20
    assert is_stale(row, "table1", 4, 1024)
    assert not is_stale(row, "table1", 4, 1024, no_repeat_ngram=20)
