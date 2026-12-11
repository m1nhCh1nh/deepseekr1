"""Nạp mô hình và sinh lời giải theo lô.

Prompt:
  * Mô hình nền, GRPO, SFT: template Bảng 1 của bài báo, lấy từ src/prompt.py
    (đúng prompt mà E2 và E3 dùng khi huấn luyện), đưa vào dạng văn bản thô.
  * DeepSeek-R1-Distill (mô hình tham chiếu): là chat model nên phải qua chat template
    (<｜User｜>...<｜Assistant｜><think>\\n). Đưa văn bản thô khiến nó sinh ngay "</answer><EOS>".
    Lời dẫn theo khuyến nghị của DeepSeek cho bài toán: đáp án cuối đặt trong \\boxed{}.
    Bản trước yêu cầu R1 dùng thẻ <answer>, khiến nó hay đóng phần suy luận bằng </answer>
    thay vì </think> (18,7% mẫu GSM8K) và bị chấm là không có đáp án.

Tốc độ: nhiều câu hỏi được gom vào một lô (đệm trái), thay vì sinh từng câu một.

Chặn vòng lặp (tùy chọn, mặc định tắt): xem LoopBreaker.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from src.prompt import build_prompt

# Chỉ dùng cho R1-Distill (qua chat template).
R1_USER_TEMPLATE = (
    "{problem}\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}."
)

PROMPT_SHARED = "table1"     # src/prompt.py
PROMPT_R1 = "r1_boxed"       # bản trước: "r1_chat" (lời dẫn yêu cầu thẻ <answer>)


LOOP_MAX_OCCURRENCES = 2     # một đoạn n token được xuất hiện tối đa 2 lần trong phần sinh ra


class LoopBreaker(LogitsProcessor):
    """Chặn vòng lặp vô hạn: không cho một đoạn `n` token xuất hiện lần thứ ba trong phần sinh ra.

    Lý do: mô hình SFT đôi khi kẹt ("Wait, wait, wait. Wait, wait, ...") đến hết giới hạn token.
    Với n = 20, 99% mẫu SFT bị cắt trên GSM8K lặp một đoạn 20 token từ 3 lần trở lên, còn lời
    giải đúng thì hiếm khi (dưới 1% trên GSM8K, khoảng 6% trên MATH-500).

    Khác `no_repeat_ngram_size` của transformers ở ba điểm: chỉ xét phần sinh ra (được phép chép
    lại đề bài), cho phép nhắc lại một lần, và cập nhật dần nên không chậm đi khi chuỗi dài.
    Mỗi lần gọi generate phải tạo một đối tượng mới.
    """

    def __init__(self, n, prompt_len, eos_ids=(), max_occurrences=LOOP_MAX_OCCURRENCES):
        if n < 2:
            raise ValueError("n phải >= 2")
        self.n, self.prompt_len, self.eos_ids = n, prompt_len, set(eos_ids)
        self.max_occurrences = max_occurrences
        self.rows = None          # mỗi hàng: [token đã sinh, {(n-1) token trước: {token kế: số lần}}, đã xong?]
        self.n_blocked = 0        # số lần đã chặn (để thống kê)

    def __call__(self, input_ids, scores):
        if self.rows is None:
            self.rows = [[[], {}, False] for _ in range(input_ids.shape[0])]
        n = self.n
        new_len = input_ids.shape[1] - self.prompt_len
        if new_len > 0:
            done_len = len(self.rows[0][0])
            new_cols = input_ids[:, self.prompt_len + done_len:].tolist()
            for row, new in zip(self.rows, new_cols):
                toks, counts, _ = row
                for t in new:
                    toks.append(t)
                    if t in self.eos_ids:
                        row[2] = True
                    if len(toks) >= n:
                        nxt = counts.setdefault(tuple(toks[-n:-1]), {})
                        nxt[t] = nxt.get(t, 0) + 1
        for b, (toks, counts, finished) in enumerate(self.rows):
            if finished or len(toks) < n - 1:
                continue
            nxt = counts.get(tuple(toks[len(toks) - (n - 1):]))
            if nxt:
                banned = [t for t, c in nxt.items() if c >= self.max_occurrences and t not in self.eos_ids]
                if banned:
                    scores[b, banned] = float("-inf")
                    self.n_blocked += 1
        return scores


def is_r1(tokenizer):
    name = getattr(tokenizer, "name_or_path", "").lower()
    return "deepseek" in name or "r1-distill" in name


def prompt_id(tokenizer):
    return PROMPT_R1 if is_r1(tokenizer) else PROMPT_SHARED


def build_prompt_text(tokenizer, problem):
    """Trả về (văn bản prompt, add_special_tokens)."""
    if is_r1(tokenizer):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": R1_USER_TEMPLATE.format(problem=problem)}],
            tokenize=False, add_generation_prompt=True,   # kết thúc bằng <｜Assistant｜><think>\n
        )
        return text, False            # template đã có sẵn <bos>
    return build_prompt(problem), True


def load_model(model_name, adapter=None, adapter_revision=None, adapter_subfolder=None):
    """Nạp mô hình lên một GPU. Có `adapter` thì nạp LoRA rồi gộp vào trọng số nền.

    `adapter_subfolder`: thư mục con chứa adapter trong repo (vd "final", "checkpoint-100").
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # bắt buộc khi sinh theo lô với mô hình decoder-only

    use_cuda = torch.cuda.is_available()
    kwargs = dict(
        # Muốn dùng GPU nào thì đặt CUDA_VISIBLE_DEVICES khi chạy.
        device_map={"": 0} if use_cuda else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    dtype = torch.float16 if use_cuda else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **kwargs)
    except TypeError:          # transformers cũ chưa có tham số `dtype`
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **kwargs)

    if adapter:
        from peft import PeftModel
        extra = {k: v for k, v in (("revision", adapter_revision), ("subfolder", adapter_subfolder)) if v}
        model = PeftModel.from_pretrained(model, adapter, **extra)
        model = model.merge_and_unload()      # gộp LoRA => tốc độ sinh như mô hình nền
    model.eval()
    return model, tokenizer


def get_eos_ids(model, tokenizer):
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(int(x) for x in gen_eos)
    return sorted(ids)


@torch.inference_mode()
def generate_batch(
    model, tokenizer, problems, n_samples=4,
    max_new_tokens=1024, temperature=0.6, top_p=0.95, no_repeat_ngram=0
):
    """Sinh n_samples mẫu cho mỗi đề trong `problems` bằng MỘT lần gọi generate.

    Trả về list (cùng thứ tự với `problems`), mỗi phần tử là dict:
    texts (đã cắt tại EOS), finished (có tự kết thúc không), n_tokens.
    `no_repeat_ngram` > 0: bật LoopBreaker với n = giá trị đó (0 = tắt, như các lần chạy trước).
    """
    built = [build_prompt_text(tokenizer, p) for p in problems]
    prompts, add_special = [b[0] for b in built], built[0][1]
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=add_special)
    device = model.get_input_embeddings().weight.device
    # Thứ tự hàng: đề 0 mẫu 0..n-1, đề 1 mẫu 0..n-1, ...
    input_ids = enc["input_ids"].to(device).repeat_interleave(n_samples, dim=0)
    attention_mask = enc["attention_mask"].to(device).repeat_interleave(n_samples, dim=0)
    eos_ids = get_eos_ids(model, tokenizer)
    extra = {}
    if no_repeat_ngram:
        extra["logits_processor"] = LogitsProcessorList(
            [LoopBreaker(no_repeat_ngram, input_ids.shape[1], eos_ids)])

    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_ids,
        use_cache=True,
        **extra,
    )
    generated = output_ids[:, input_ids.shape[1]:].tolist()

    r1 = is_r1(tokenizer)
    results = []
    for q in range(len(problems)):
        texts, finished, n_tokens = [], [], []
        for row in generated[q * n_samples:(q + 1) * n_samples]:
            cut = next((i for i, t in enumerate(row) if t in eos_ids), None)
            done = cut is not None
            ids = row[:cut] if done else row           # bỏ EOS và toàn bộ token đệm phía sau
            text = tokenizer.decode(ids, skip_special_tokens=False)
            if r1:
                text = "<think>\n" + text              # template đã chứa thẻ mở, ghép lại để chấm format
            texts.append(text)
            finished.append(done)
            n_tokens.append(len(ids))
        results.append({"texts": texts, "finished": finished, "n_tokens": n_tokens})
    return results


def generate_samples(model, tokenizer, problem, n_samples=4,
                     max_new_tokens=1024, temperature=0.6, top_p=0.95, no_repeat_ngram=0):
    """Sinh cho một đề (giữ lại cho tương thích với mã cũ)."""
    return generate_batch(model, tokenizer, [problem], n_samples=n_samples,
                          max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                          no_repeat_ngram=no_repeat_ngram)[0]
