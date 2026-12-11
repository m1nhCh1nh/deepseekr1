"""
Danh gia E2 (SV2): base, GRPO main (checkpoint 100/200/300) va ablation tren GSM8K, MATH-500.

Dat file nay o src/eval/eval_e2.py va chay tu thu muc goc repo:
    python -m src.eval.eval_e2 --models base main_300 ablation --datasets gsm8k math500
    python -m src.eval.eval_e2 --models main_100 main_200 --datasets math500 --k 1   # nhe hon
    python -m src.eval.eval_e2 --table                                               # gop bang ket qua

Mac dinh theo README: k=4, nhiet do 0.6, top-p 0.95, toi da 1024 token, seed 42,
GSM8K = 500 bai dau cua test, MATH-500 = toan bo 500 bai.

Moi (model, dataset) ghi ra:
    <out>/<model>__<dataset>__<tag>.jsonl   (toan bo phan hoi + diem tung mau)
    <out>/<model>__<dataset>__<tag>.json    (so lieu tong hop)
Chay lai se bo qua cac cap da co file .json (dung --force de chay lai).
"""
import argparse, glob, gc, json, os, re, sys, tempfile
from collections import Counter

import numpy as np

sys.path.insert(0, os.getcwd())

BASE = "Qwen/Qwen2.5-Math-1.5B"
SEED = 42

# name -> (repo adapter, thu muc con). None = mo hinh nen.
MODELS = {
    "base":         (None, None),
    "main_100":     ("LeSinh666/r1-mini-grpo", "checkpoint-100"),
    "main_200":     ("LeSinh666/r1-mini-grpo", "checkpoint-200"),
    "main_300":     ("LeSinh666/r1-mini-grpo", "final"),
    "ablation":     ("LeSinh666/r1-mini-grpo-noformat", "final"),
}

REFLECT10 = ["wait", "hmm", "but", "however", "alternatively", "recheck",
             "verify", "check", "mistake", "let me"]

# ---------------------------------------------------------------- prompt
try:
    from src.prompt import build_prompt  # prompt chung cua ca nhom
except Exception:  # ban sao y het src/prompt.py, chi dung khi khong import duoc
    TEMPLATE = (
        "A conversation between User and Assistant. The user asks a question, and the "
        "Assistant solves it. The assistant first thinks about the reasoning process in "
        "the mind and then provides the user with the answer. The reasoning process and "
        "answer are enclosed within <think> </think> and <answer> </answer> tags, "
        "respectively, i.e., <think> reasoning process here </think> "
        "<answer> answer here </answer>. User: {problem} Assistant:"
    )

    def build_prompt(problem):
        return TEMPLATE.format(problem=problem.strip())


# ---------------------------------------------------------- trich dap an
def last_boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(s) and depth:
        depth += (s[j] == "{") - (s[j] == "}")
        j += 1
    return s[i + 7:j - 1] if depth == 0 else None


def answer_tag(text):
    """Dap an trong the <answer> dau tien; uu tien noi dung \\boxed ben trong."""
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if not m:
        return None
    inner = m.group(1).strip()
    return last_boxed(inner) or inner


def lenient_answer(text):
    """the answer -> \\boxed cuoi -> so cuoi cung."""
    a = answer_tag(text)
    if a is not None:
        return a
    b = last_boxed(text)
    if b is not None:
        return b
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def format_ok(text):
    """Giong format_reward: dung mot cap the, dung thu tu, khong rong, khong co chu truoc <think>."""
    t = text.strip()
    if (t.count("<think>"), t.count("</think>"), t.count("<answer>"), t.count("</answer>")) != (1, 1, 1, 1):
        return False
    m = re.match(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", t, re.S)
    return bool(m and m.group(1).strip() and m.group(2).strip())


# ------------------------------------------------------------ so khop
def norm(s):
    s = s.strip().replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\!", "").replace("{,}", ",")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    if re.fullmatch(r"-?[\d,]+\.?\d*", s.strip()):
        s = s.replace(",", "")
    return s.strip().rstrip(".")


def _builtin_match(pred, gold):
    if pred is None or not pred.strip():
        return False
    p, g = norm(pred), norm(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-6
    except ValueError:
        pass
    # hai chu/so chi cach nhau bang khoang trang: khong de "a b" == "ab"
    if re.search(r"[A-Za-z0-9]\s+[A-Za-z0-9]", p) or re.search(r"[A-Za-z0-9]\s+[A-Za-z0-9]", g):
        return re.sub(r"\s+", " ", p) == re.sub(r"\s+", " ", g)
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f"${g}$"), parse(f"${p}$")))
    except Exception:
        return False


MATCHER_CANDIDATES = ["src.rl.answer_utils", "src.answer_utils", "src.eval.answer_utils", "src.rl.reward"]
MATCHER_FUNCS = ("answers_match", "match_answer", "is_equivalent", "answer_matches")
_MATCH = {"fn": None, "name": "builtin", "errors": 0}


def init_matcher(module=None, required=False):
    """Dung answers_match() cua repo (cung ham luc huan luyen). Khong thay thi canh bao / dung lai."""
    import importlib
    for mod_name in ([module] if module else MATCHER_CANDIDATES):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for fn_name in MATCHER_FUNCS:
            fn = getattr(mod, fn_name, None)
            if not callable(fn):
                continue
            try:  # kiem tra nhanh de chac chan thu tu tham so va ket qua hop ly
                ok = bool(fn("5", "5")) and not bool(fn("5", "6")) and not bool(fn("a b", "ab"))
            except Exception:
                ok = False
            if ok:
                _MATCH.update(fn=fn, name=f"{mod_name}.{fn_name}")
                print(f"[matcher] dung {mod_name}.{fn_name}")
                return
            print(f"[matcher] {mod_name}.{fn_name} khong qua kiem tra nhanh, bo qua")
    msg = "[matcher] KHONG tim thay answers_match() trong repo"
    if required:
        raise SystemExit(msg + " -> dung --matcher <module> hoac sua MATCHER_CANDIDATES")
    print(msg + "; dang dung ban gon _builtin_match (co the KHAC luc huan luyen!)")


def is_correct(pred, gold):
    if pred is None or not str(pred).strip():
        return False
    fn = _MATCH["fn"]
    if fn is None:
        return _builtin_match(pred, gold)
    try:
        return bool(fn(pred, gold))
    except Exception:
        _MATCH["errors"] += 1
        return _builtin_match(pred, gold)


def vote(preds, gold):
    c = Counter(norm(p) for p in preds if p is not None and norm(p))
    return bool(c) and is_correct(c.most_common(1)[0][0], gold)


# ---------------------------------------------------------------- du lieu
def load_data(name, limit):
    from datasets import load_dataset
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        data = [(r["question"], r["answer"].split("####")[-1].strip()) for r in ds][:500]
    else:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        data = [(r["problem"], r["answer"]) for r in ds][:500]
    return data[:limit] if limit else data


# --------------------------------------------------------------- sinh
def load_hf(adapter, sub, gpu):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map={"": gpu})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, subfolder=sub).merge_and_unload()
    return model.eval(), tok


def generate_hf(model, tok, prompts, a):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])
    nret = 1 if a.greedy else a.k
    kw = dict(max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
    kw.update(do_sample=False) if a.greedy else kw.update(
        do_sample=True, temperature=a.temp, top_p=a.top_p, num_return_sequences=nret)
    res = []
    with torch.no_grad():
        for i in range(0, len(prompts), a.bs):
            batch = prompts[i:i + a.bs]
            enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, **kw)[:, enc["input_ids"].shape[1]:]
            for j in range(len(batch)):
                group = []
                for r in range(nret):
                    ids = out[j * nret + r].tolist()
                    cut = next((t for t, x in enumerate(ids) if x in eos), None)
                    trunc = cut is None
                    ids = ids if trunc else ids[:cut]
                    group.append((tok.decode(ids, skip_special_tokens=True), len(ids), trunc))
                res.append(group)
            print(f"  {min(i + a.bs, len(prompts))}/{len(prompts)}", flush=True)
    return res


def generate_vllm(adapter, sub, prompts, a):
    """Tuy chon, nhanh hon nhieu. Chua chay thu; moi lan chay nen chi mot model (--models mot_ten)."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from huggingface_hub import snapshot_download
    llm = LLM(BASE, dtype="float16", enable_lora=bool(adapter), max_lora_rank=16,
              gpu_memory_utilization=0.85, max_model_len=2048, seed=SEED)
    sp = SamplingParams(n=1 if a.greedy else a.k, temperature=0.0 if a.greedy else a.temp,
                        top_p=1.0 if a.greedy else a.top_p, max_tokens=a.max_new, seed=SEED)
    lora = None
    if adapter:
        local = snapshot_download(adapter, allow_patterns=[f"{sub}/*"])
        lora = LoRARequest(sub, 1, os.path.join(local, sub))
    outs = llm.generate(prompts, sp, lora_request=lora)
    return [[(o.text, len(o.token_ids), o.finish_reason == "length") for o in r.outputs] for r in outs]


# ---------------------------------------------------------- cham diem
def score(data, gens):
    rows = []
    for (q, gold), group in zip(data, gens):
        samples, sp_list, lp_list = [], [], []
        for text, n, trunc in group:
            sp, lp = answer_tag(text), lenient_answer(text)
            low = text.lower()
            samples.append(dict(
                response=text, n_tokens=n, truncated=trunc,
                strict_pred=sp, lenient_pred=lp,
                strict=is_correct(sp, gold), lenient=is_correct(lp, gold), fmt=format_ok(text),
                wait=len(re.findall(r"\bwait\b", low)), hmm=len(re.findall(r"\bhmm\b", low)),
                reflect10=sum(len(re.findall(rf"\b{w}\b", low)) for w in REFLECT10)))
            sp_list.append(sp)
            lp_list.append(lp)
        rows.append(dict(question=q, gold=gold, samples=samples,
                         cons_strict=vote(sp_list, gold), cons_lenient=vote(lp_list, gold)))
    return rows


def boot(x, n=2000):
    rng = np.random.default_rng(0)
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(rows, meta):
    flat = [s for r in rows for s in r["samples"]]
    mean = lambda k: float(np.mean([s[k] for s in flat]))
    per_s = [np.mean([s["strict"] for s in r["samples"]]) for r in rows]
    per_l = [np.mean([s["lenient"] for s in r["samples"]]) for r in rows]
    cons_s = [r["cons_strict"] for r in rows]
    cons_l = [r["cons_lenient"] for r in rows]
    done = [s["n_tokens"] for s in flat if not s["truncated"]]
    return dict(
        **meta, n_problems=len(rows), n_samples=len(flat),
        strict_pass1=float(np.mean(per_s)), strict_pass1_ci=boot(per_s),
        lenient_pass1=float(np.mean(per_l)), lenient_pass1_ci=boot(per_l),
        strict_cons=float(np.mean(cons_s)), strict_cons_ci=boot(cons_s),
        lenient_cons=float(np.mean(cons_l)), lenient_cons_ci=boot(cons_l),
        format_rate=mean("fmt"), truncated_rate=mean("truncated"),
        avg_tokens=mean("n_tokens"), avg_tokens_finished=float(np.mean(done)) if done else None,
        very_short_rate=float(np.mean([s["n_tokens"] < 20 for s in flat])),
        wait_per_resp=mean("wait"), hmm_per_resp=mean("hmm"), reflect10_per_resp=mean("reflect10"))


# ------------------------------------------------------------------ bang
def make_table(out, tag=None):
    """Chi doc file tong hop hop le cua E2: <model>__<dataset>__<tag>.json, model nam trong MODELS."""
    rows = []
    for p in sorted(glob.glob(f"{out}/*__*__*.json")):
        try:
            r = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if r.get("model") not in MODELS or "strict_pass1" not in r:
            continue
        if tag and r.get("tag") != tag:
            continue
        rows.append(r)
    if not rows:
        print("Khong co file ket qua hop le trong", out, f"(tag={tag})")
        return
    order = {m: i for i, m in enumerate(MODELS)}
    rows.sort(key=lambda r: (r["dataset"], r["tag"], order[r["model"]]))
    print(f"\nBang ket qua ({out}, tag={tag or 'tat ca'}):")
    print("| Dataset | Cau hinh | Model | Strict pass@1 [CI95] | Lenient pass@1 | Strict cons@k | Lenient cons@k "
          "| Dai TB | Bi cat | Dung dinh dang | wait | hmm | Matcher |")
    print("|" + "---|" * 13)
    for r in rows:
        ci = r["strict_pass1_ci"]
        print(f"| {r['dataset']} | {r['tag']} | {r['model']} "
              f"| {r['strict_pass1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {r['lenient_pass1']:.3f} "
              f"| {r['strict_cons']:.3f} | {r['lenient_cons']:.3f} | {r['avg_tokens']:.0f} "
              f"| {r['truncated_rate']:.1%} | {r['format_rate']:.1%} "
              f"| {r['wait_per_resp']:.3f} | {r['hmm_per_resp']:.3f} | {r.get('matcher', '?')} |")


def _atomic_write(path, writer):
    """Ghi file tam trong cung thu muc roi thay the atomically."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".eval_e2_", dir=directory)
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            writer(f)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def valid_output_pair(base, model, dataset, tag):
    """Kiem tra ca .json va .jsonl truoc khi bo qua cap da chay."""
    json_path, jsonl_path = base + ".json", base + ".jsonl"
    if not (os.path.exists(json_path) and os.path.exists(jsonl_path)):
        return False
    try:
        with open(json_path, encoding="utf-8") as f:
            summary = json.load(f)
        if (summary.get("model") != model or summary.get("dataset") != dataset
                or summary.get("tag") != tag):
            return False
        n_problems = summary.get("n_problems")
        n_samples = summary.get("n_samples")
        k = summary.get("k")
        if not all(isinstance(v, int) and v >= 1 for v in (n_problems, n_samples, k)):
            return False
        if n_samples != n_problems * k:
            return False
        with open(jsonl_path, encoding="utf-8") as f:
            count = 0
            for line in f:
                json.loads(line)
                count += 1
            return count == n_problems
    except (OSError, ValueError, TypeError):
        return False


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--datasets", nargs="+", default=["gsm8k", "math500"], choices=["gsm8k", "math500"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--greedy", action="store_true", help="k=1, khong lay mau")
    ap.add_argument("--bs", type=int, default=16, help="so bai moi lo (moi bai sinh k mau)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="chay thu voi it bai")
    ap.add_argument("--out", default="results/e2/eval")
    ap.add_argument("--force", action="store_true",
                    help="chay lai va GHI DE ket qua cua cac cap da co (mac dinh: bo qua cap co .json + .jsonl hop le)")
    ap.add_argument("--table", action="store_true", help="chi in bang tu cac file .json da co")
    ap.add_argument("--all_tags", action="store_true", help="bang: hien moi cau hinh, khong loc theo --k/--max_new")
    ap.add_argument("--matcher", default=None, help="module chua answers_match, vd src.rl.answer_utils")
    ap.add_argument("--require_matcher", action="store_true",
                    help="dung han neu khong tim thay answers_match cua repo (khuyen dung khi chay that)")
    a = ap.parse_args()

    if a.k < 1:
        ap.error("--k phai >= 1")
    if a.max_new < 1:
        ap.error("--max_new phai >= 1")
    if a.limit is not None and a.limit < 1:
        ap.error("--limit phai >= 1")
    if a.gpu < 0:
        ap.error("--gpu phai >= 0")

    tag = "greedy" if a.greedy else f"k{a.k}"
    tag += f"_len{a.max_new}"
    if not a.greedy:
        tag += f"_t{a.temp:g}_p{a.top_p:g}"
    tag += f"_{a.backend}"
    if a.limit:
        tag += f"_n{a.limit}"  # ket qua chay thu khong bao gio bi coi la ket qua day du
    if a.table:
        make_table(a.out, None if a.all_tags else tag)
        return
    os.makedirs(a.out, exist_ok=True)
    init_matcher(a.matcher, a.require_matcher)

    import torch
    if a.backend == "hf" and (not torch.cuda.is_available() or torch.cuda.device_count() <= a.gpu):
        raise RuntimeError(f"GPU {a.gpu} khong kha dung; torch.cuda.device_count()={torch.cuda.device_count()}")
    for model_name in a.models:
        adapter, sub = MODELS[model_name]
        todo = []
        for d in a.datasets:
            base = f"{a.out}/{model_name}__{d}__{tag}"
            if a.force or not valid_output_pair(base, model_name, d, tag):
                todo.append(d)
        if not todo:
            print(f"[skip] {model_name}: da co du ket qua")
            continue
        print(f"=== {model_name} ({adapter or 'nen'} {sub or ''}) ===", flush=True)
        model = tok = None
        if a.backend == "hf":
            model, tok = load_hf(adapter, sub, a.gpu)
        for d in todo:
            data = load_data(d, a.limit)
            prompts = [build_prompt(q) for q, _ in data]
            torch.manual_seed(SEED)
            gens = generate_hf(model, tok, prompts, a) if a.backend == "hf" \
                else generate_vllm(adapter, sub, prompts, a)
            rows = score(data, gens)
            meta = dict(model=model_name, adapter=adapter, subfolder=sub, dataset=d, tag=tag,
                        k=1 if a.greedy else a.k, max_new=a.max_new, temp=None if a.greedy else a.temp,
                        top_p=None if a.greedy else a.top_p, seed=SEED, matcher=_MATCH["name"])
            base = f"{a.out}/{model_name}__{d}__{tag}"
            _atomic_write(base + ".jsonl",
                          lambda f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in rows])
            summ = summarize(rows, meta)
            _atomic_write(base + ".json",
                          lambda f: json.dump(summ, f, indent=2, ensure_ascii=False))
            print(json.dumps({k: v for k, v in summ.items() if not k.endswith("_ci")}, indent=1))
            if _MATCH["errors"]:
                print(f"[canh bao] {_MATCH['errors']} lan answers_match bao loi, da dung _builtin_match thay the")
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    make_table(a.out, None if a.all_tags else tag)


if __name__ == "__main__":
    main()
