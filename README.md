# Tái lập thực nghiệm DeepSeek-R1 ở quy mô 1.5B

| Thông tin | Chi tiết |
|---|---|
| **Tên học phần** | Các hệ thống thông minh |
| **Lớp học phần** | 22Nh10 |
| **Tên đề tài** | Tái lập thực nghiệm DeepSeek-R1 ở quy mô 1.5B |
| **Bài báo nền tảng** | [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) (arXiv 2501.12948v2) |

## Thành viên nhóm

| Họ và tên | MSV | GitHub ID (theo dõi đóng góp) | Email |
|---|---:|---|---|
| Nguyễn Nhật Hoàng | 102220105 | [Hoang17072004](https://github.com/Hoang17072004) | [nguyennhathoang17072004@gmail.com](mailto:nguyennhathoang17072004@gmail.com) |
| Lê Nguyễn Phúc Sinh | 102220123 | [LSinh1810](https://github.com/LSinh1810) | [leesin17531@gmail.com](mailto:leesin17531@gmail.com) |
| Phan Minh Chính | 102220137 | [m1nhCh1nh](https://github.com/m1nhCh1nh) | [phanminhchinh982018@gmail.com](mailto:phanminhchinh982018@gmail.com) |

Đồ án kiểm tra lại ba luận điểm của bài báo trên mô hình `Qwen/Qwen2.5-Math-1.5B`, với phần cứng là Kaggle GPU T4.

Nhóm không tái lập nguyên pipeline của bài báo mà trả lời ba câu hỏi:

| | Thực nghiệm | Câu hỏi | Phụ trách |
|---|---|---|---|
| RQ1 | **E2**: R1-Zero thu nhỏ bằng GRPO | GRPO với phần thưởng accuracy + format có làm tăng độ chính xác, độ dài suy luận và tần suất từ phản tư không? | SV2 |
| RQ2 | **E3**: Distillation so với RL | Với cùng tập bài và ngân sách GPU tương đương, SFT trên quỹ đạo của R1 có vượt RL trực tiếp không? | SV3 |
| RQ3 | **E1**: cons@k và độ dài sinh | cons@k và độ dài sinh tối đa ảnh hưởng thế nào đến độ chính xác? | SV1 |

## Cấu trúc repo

```
configs/          file cấu hình của từng thực nghiệm (sft.yaml, ...)
data/             script tải và chuẩn bị dữ liệu (dữ liệu thật nằm trên Hugging Face Hub)
src/prompt.py     template prompt dùng chung cho cả ba thực nghiệm
src/eval/         thư viện đánh giá (SV1)
src/rl/           GRPO (SV2)
src/sft/          SFT (SV3)
src/analysis/     script sinh bảng và hình (SV1)
results/e1|e2|e3  file kết quả gốc của từng thực nghiệm
notebooks/        notebook chạy trên Kaggle và demo
docs/             ghi chú kỹ thuật
```

## Cài đặt

```bash
git clone https://github.com/m1nhCh1nh/deepseekr1.git
cd deepseekr1
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Huấn luyện và đánh giá chạy trên Kaggle (GPU T4, bật Internet, thêm secret `HF_TOKEN`). Máy cá nhân chỉ dùng để viết mã và chạy thử nhỏ.

## Thiết lập chung

| Yếu tố | Giá trị |
|---|---|
| Mô hình nền | `Qwen/Qwen2.5-Math-1.5B` (bản base). Dự phòng: `Qwen/Qwen2.5-0.5B` |
| Prompt | Template ở Bảng 1 của bài báo, đầu ra `<think>...</think><answer>...</answer>`, xem [`src/prompt.py`](src/prompt.py) |
| Tập huấn luyện chung | [`m1nhch1nh/math-r1-2400`](https://huggingface.co/datasets/m1nhch1nh/math-r1-2400), 2.400 bài MATH. E2 chỉ dùng đề và đáp án, E3 dùng thêm lời giải của R1 |
| Đánh giá chính | GSM8K test (500 bài đầu) và MATH-500; k=4, nhiệt độ 0.6, top-p 0.95, tối đa 1.024 token |
| So khớp đáp án | `math-verify` cho MATH/AIME, so sánh số cho GSM8K |
| Seed | 42 |

## Dữ liệu

Tập huấn luyện chung: **https://huggingface.co/datasets/m1nhch1nh/math-r1-2400**

```python
from datasets import load_dataset
ds = load_dataset("m1nhch1nh/math-r1-2400", split="train")
```

| Cột | Ý nghĩa |
|---|---|
| `prompt` | Đầu vào, đã áp template |
| `answer` | Đáp án gốc của MATH, dùng để tính reward và chấm điểm |
| `completion` | Lời giải của DeepSeek-R1 dạng `<think>...</think><answer>\boxed{...}</answer>`. **Chỉ E3 dùng**, E2 không được dùng |

- **Nguồn:** [`rasbt/math_distill`](https://huggingface.co/datasets/rasbt/math_distill), file `data/deepseek-r1-math-train.json`: 12.000 bài MATH train do DeepSeek-R1 giải, không chứa các bài MATH-500. Giấy phép **Apache-2.0**.
- **Lọc** ([`data/prepare_dataset.py`](data/prepare_dataset.py), số liệu ở [`data/processed/stats.json`](data/processed/stats.json)):

  | Bước | Số bài |
  |---|---|
  | Bài gốc | 12.000 |
  | Loại vì trùng đề | 1 |
  | Loại vì thiếu trường hoặc thiếu `\boxed{}` | 41 |
  | Loại vì lời giải dài hơn 900 token (hoặc tổng dài hơn 1.024) | 8.353 |
  | Loại vì R1 giải sai (kiểm bằng math-verify) | 27 |
  | Đạt mọi bộ lọc | 3.578 |
  | **Lấy ngẫu nhiên (seed 42)** | **2.400** |

  Lời giải dài trung bình 625 token, trung vị 633, tối đa 900 (tokenizer Qwen2.5-Math).
- **Hạn chế:** lọc theo độ dài làm tập nghiêng về các bài dễ hơn, vì bài khó thường có lời giải dài.

Dựng lại từ đầu và đẩy lên Hub:

```bash
python data/prepare_dataset.py                        # ghi data/processed/math_r1_2400.jsonl và stats.json
python data/push_dataset.py --repo <hf-user>/math-r1-2400
```

## E1: cons@k và độ dài sinh (SV1)

E1 đánh giá **500 câu GSM8K test và 500 câu MATH-500**, mỗi câu sinh 4 mẫu với nhiệt độ 0.6,
top-p 0.95, tối đa **1.024 token** và seed 42. Notebook chạy Kaggle bản v3:
[`notebooks/e1_eval_kaggle_v3.ipynb`](notebooks/e1_eval_kaggle_v3.ipynb). Bản
[`notebooks/e1_eval_kaggle.ipynb`](notebooks/e1_eval_kaggle.ipynb) được giữ nguyên các output
cũ để tham khảo, không dùng làm notebook chạy lại theo bộ chấm v3.

Lần chạy Kaggle v3 đã hoàn tất. Prompt R1 yêu cầu đáp án trong `\boxed{}` (thay cho `<answer>`),
và bộ chấm xử lý các câu trả lời đã kết thúc dù thiếu thẻ đóng `</think>`. Raw JSONL, bảng CSV
và các biểu đồ nằm trong [`results/e1/`](results/e1/). Các metric hiệu năng được giữ theo lần
chạy Kaggle; riêng `format_accuracy` được tính lại offline từ raw JSONL theo format của từng prompt.

| Mô hình | GSM8K pass@1 | GSM8K cons@4 | MATH-500 pass@1 | MATH-500 cons@4 | Độ dài TB (token) | Format accuracy (GSM8K / MATH-500) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B (nền) | 0.727 | 0.826 | 0.547 | 0.620 | 368 | 0.102 / 0.034 |
| DeepSeek-R1-Distill-Qwen-1.5B | 0.284 | 0.502 | 0.038 | 0.070 | 993 | 0.2895 / 0.035 |

| Mô hình | Bộ | pass@1 (95% CI) | cons@1 | cons@4 | pass@1 mẫu tự kết thúc | Bị cắt ở 1.024 token | Token TB |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen nền | GSM8K | 0.727 (0.698–0.756) | 0.716 | 0.826 | 0.734 | 1.3% | 242.990 |
| Qwen nền | MATH-500 | 0.547 (0.516–0.581) | 0.536 | 0.620 | 0.615 | 12.4% | 492.972 |
| R1-Distill | GSM8K | 0.284 (0.258–0.312) | 0.304 | 0.502 | 0.970 | 71.7% | 965.518 |
| R1-Distill | MATH-500 | 0.038 (0.028–0.050) | 0.038 | 0.070 | 1.000 | 96.6% | 1020.056 |

R1 bị cắt nhiều ở giới hạn 1.024 token, đặc biệt trên MATH-500. `pass@1_finished_only` chỉ
tính các mẫu tự kết thúc nên không thay thế `pass@1` trên toàn bộ mẫu. `format_accuracy` được
tính theo format mà prompt yêu cầu: thẻ `<think>/<answer>` cho prompt `table1`, và một đáp án
không rỗng trong `\boxed{}` cho prompt `r1_boxed`. Vì vậy format của DeepSeek là 0.2895 trên
GSM8K và 0.035 trên MATH-500; các giá trị pass@1 và cons@k không đổi. Notebook hiệu chỉnh và
các output đã lưu tại [`notebooks/e1_format_accuracy_colab.ipynb`](notebooks/e1_format_accuracy_colab.ipynb),
[`summary_table_format_corrected.csv`](results/e1/summary_table_format_corrected.csv),
[`format_accuracy_counts.csv`](results/e1/format_accuracy_counts.csv) và
[`format_accuracy_corrected.png`](results/e1/format_accuracy_corrected.png).

Để tạo lại bảng và biểu đồ tổng hợp E1:

```bash
python -m src.eval.analyze --limit 500 --results results/e1
python -m src.analysis.analyze --limit 500
```

### Thí nghiệm mở rộng E1 ở 2.048 token

Thí nghiệm đã hoàn tất: 500 câu GSM8K và 500 câu MATH-500, mỗi câu 4 mẫu, T=0.6,
top-p=0.95, seed 42, giới hạn 2.048 token. Bản chạy Kaggle là
[`notebooks/e1_eval_2048_kaggle.ipynb`](notebooks/e1_eval_2048_kaggle.ipynb); bản Colab đã chạy
xong, có output được lưu, là [`notebooks/e1_eval_2048_colab.ipynb`](notebooks/e1_eval_2048_colab.ipynb).
Raw JSONL, bảng tổng hợp và 5 biểu đồ nằm trong [`results_2048/e1/`](results_2048/e1/).

Qwen được dùng lại từ raw 2.048 token (`table1`); DeepSeek được sinh bằng prompt v3 `r1_boxed`.
Các output DeepSeek cũ dùng `r1_chat` không được trộn vào. Kết quả:

| Mô hình | Bộ | pass@1 (95% CI) | cons@1 | cons@4 | Format accuracy | Bị cắt | Token TB |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B | GSM8K | 0.718 (0.690–0.744) | 0.748 | 0.856 | 9.7% | 0.9% | 259 |
| Qwen2.5-Math-1.5B | MATH-500 | 0.557 (0.524–0.589) | 0.548 | 0.652 | 3.4% | 3.6% | 549 |
| DeepSeek-R1-Distill-Qwen-1.5B | GSM8K | 0.665 (0.635–0.696) | 0.664 | 0.822 | 70.7% | 29.5% | 1.417 |
| DeepSeek-R1-Distill-Qwen-1.5B | MATH-500 | 0.352 (0.318–0.385) | 0.352 | 0.512 | 35.5% | 64.7% | 1.853 |

`format_accuracy` kiểm tra cấu trúc theo prompt (thẻ `<think>/<answer>` với `table1`, đáp án
không rỗng trong `\boxed{}` với `r1_boxed`), không đo đáp án có đúng hay không. DeepSeek có
`pass@1_finished_only` lần lượt là 0.940 và 0.990; chỉ số này chỉ tính mẫu tự kết thúc, không
thay cho pass@1 trên toàn bộ mẫu. Tỷ lệ bị cắt vẫn cao, nhất là MATH-500.

Lượt Colab được tiếp tục sau khi đổi batch: 20 câu GSM8K đầu được sinh với `BATCH_SEQS=8`,
480 câu GSM8K còn lại và toàn bộ MATH-500 với `BATCH_SEQS=16`. Các thiết lập lấy mẫu còn lại
không đổi; seed theo lô được lưu trong raw JSONL. Bản Kaggle vẫn giữ `BATCH_SEQS=8`.
Có thể tạo lại bảng và biểu đồ bằng:

```bash
python -m src.eval.analyze --limit 500 --results results_2048/e1
```

## E2: GRPO (SV2)

E2 kiểm tra GRPO có giúp `Qwen/Qwen2.5-Math-1.5B` giải toán chính xác hơn, suy luận dài hơn và dùng nhiều từ phản tư hơn hay không. Hai adapter LoRA (r=16) học từ đề và đáp án của `m1nhch1nh/math-r1-2400`. Mỗi bước so sánh 4 phản hồi cho từng đề trong lô 8 đề. Main thưởng cả đáp án đúng và định dạng, Ablation chỉ thưởng đáp án đúng. Cả hai đã chạy 300 bước, tối đa 768 token, T=1.0, LR 1e-5.

Đánh giá theo thiết lập chung ở 1.024 token, 500 câu mỗi bộ và 4 mẫu mỗi câu. Số liệu từ [bảng tổng hợp](results/summary_table.csv).

| Bộ | Mô hình | pass@1 | cons@4 | Đúng định dạng |
|---|---|---:|---:|---:|
| GSM8K | Base | 0.727 | 0.826 | 0.102 |
| GSM8K | Main | 0.7745 | 0.824 | 0.979 |
| GSM8K | Ablation | 0.7375 | 0.812 | 0.943 |
| MATH-500 | Base | 0.547 | 0.620 | 0.034 |
| MATH-500 | Main | 0.493 | 0.552 | 0.9125 |
| MATH-500 | Ablation | 0.471 | 0.564 | 0.8205 |

Main tăng pass@1 trên GSM8K nhưng giảm trên MATH-500 so với Base. Main hơn Ablation về pass@1 và định dạng trên cả hai bộ, còn Ablation nhỉnh hơn về cons@4 trên MATH-500. Sau GRPO, lời giải ngắn hơn và ít từ phản tư hơn.

Trong [năm ví dụ trước và sau GRPO](docs/grpo_notes.md), Main thực hiện đủ hai phép chia ở bài đếm bóng và tách rõ đáp án ở bài đổi đơn vị. Ở bài bình phương của một tổng, Main nhận ra hằng đẳng thức nhưng ghi sai kết quả cuối.

**Chạy trên Kaggle:** bật GPU T4 x2 và Internet, thêm secret `HF_TOKEN`. Dùng các lệnh dưới cho bảng chính. Hai notebook [huấn luyện](notebooks/e2_grpo_kaggle.ipynb) và [đánh giá](notebooks/e2_eval.ipynb) hiện dùng tập `math-unfiltered-2400` của [thí nghiệm phụ](results/e2_unfiltered/).

**Chạy bằng dòng lệnh:**

```bash
python -m src.rl.train_grpo --config configs/e2_grpo.yaml --override grpo.max_steps=20 grpo.save_steps=10 run_name=pilot hub.repo=null  # chạy thử
python -m src.rl.train_grpo --config configs/e2_grpo.yaml                                                   # GRPO chính
python -m src.rl.train_grpo --config configs/e2_ablation.yaml                                               # GRPO không format
python -m src.rl.launch_both                                                                                  # chạy cả hai trên 2 GPU
```

- **Adapter GRPO:** [`LeSinh666/r1-mini-grpo`](https://huggingface.co/LeSinh666/r1-mini-grpo/tree/main)
- **Adapter GRPO không format:** [`LeSinh666/r1-mini-grpo-noformat`](https://huggingface.co/LeSinh666/r1-mini-grpo-noformat/tree/main)

## E3: SFT trên quỹ đạo của DeepSeek-R1 (SV3)

LoRA trên `Qwen/Qwen2.5-Math-1.5B`, học lời giải của R1 trong tập chung. Loss chỉ tính trên phần trả lời (`<think>` + `<answer>`), không tính trên prompt.

| Tham số | Giá trị |
|---|---|
| LoRA | r=16, alpha=32, dropout 0.05, áp lên `q,k,v,o,gate,up,down_proj` |
| Learning rate | 1e-4, warmup 5%, giảm theo cosine |
| Epoch | 2 |
| Lô | 4 × gradient accumulation 4 = 16, tức 300 bước cập nhật |
| Độ dài tối đa | 1.024 token |
| Độ chính xác số & bộ nhớ | Trọng số nền `fp16` + LoRA `fp32` (autocast) + `gradient_checkpointing: true` trên T4 |

Cấu hình đầy đủ: [`configs/sft.yaml`](configs/sft.yaml). Tham số nào cũng ghi đè được bằng dòng lệnh.

**Chạy trên Kaggle:** mở [`notebooks/e3_sft_kaggle.ipynb`](notebooks/e3_sft_kaggle.ipynb), bật GPU T4 x2 và Internet, thêm secret `HF_TOKEN`.
- Chạy thử: `TRIAL = True` (100 mẫu, 1 epoch).
- Chạy chính: `TRIAL = False` → **Save Version → Save & Run All**.

**Chạy bằng dòng lệnh:**

```bash
python src/sft/train_sft.py --config configs/sft.yaml --max_samples 100 --epochs 1          # chạy thử
python src/sft/train_sft.py --config configs/sft.yaml --hub_repo <hf-user>/qwen2.5-math-1.5b-sft-r1
# Hết VRAM: thêm --gradient_checkpointing hoặc --batch_size 2 --grad_accum 8
```

Đầu ra trong `output_dir`: `adapter/`, `train_log.csv` (loss theo bước), `run_info.json` (cấu hình, commit, giờ GPU, VRAM đỉnh), `preview.json` (vài câu sinh thử). Sau mỗi epoch, adapter được lưu và đẩy lên Hub, nên đánh giá được cả bản epoch 1 qua lịch sử commit.

- **Adapter:** [`m1nhch1nh/qwen2.5-math-1.5b-sft-r1`](https://huggingface.co/m1nhch1nh/qwen2.5-math-1.5b-sft-r1) (epoch 1: commit `1d94f99`, epoch 2: commit `1d61a1c`)
- **Thời gian chạy:** 4.019 giây (~67 phút, **1.12 giờ GPU** trên 1× Tesla T4), VRAM đỉnh **11.25 GB**
- **Đường loss:** `1.0669` (bước 10) → `0.5878` (epoch 1) → `0.5487` (epoch 2); log và ghi chú gốc ở [`results/e3/`](results/e3/)

### Đánh giá mô hình SFT

Chấm bằng bộ đánh giá chung `src/eval/run.py` với cùng cấu hình E1 (500 câu mỗi bộ, 4 mẫu, T=0.6, top-p 0.95, tối đa 1.024 token, prompt chung). Notebook: [`notebooks/e3_eval_kaggle.ipynb`](notebooks/e3_eval_kaggle.ipynb).

```bash
python -m src.eval.run --model base --adapter m1nhch1nh/qwen2.5-math-1.5b-sft-r1 --tag sft --limit 500 --out results/e3
python -m src.eval.run --model base --adapter m1nhch1nh/qwen2.5-math-1.5b-sft-r1 --adapter-revision 1d94f99 --tag sft_ep1 --limit 500 --out results/e3/epoch1
```

| Mô hình | Bộ | pass@1 | cons@4 | Bị cắt ở 1.024 token | pass@1 (mẫu tự kết thúc) | Đúng định dạng | Token TB | Từ phản tư |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SFT (epoch 2) | GSM8K | 0.767 | 0.862 | 12.8% | 0.879 | 0.872 | 569 | 21.6 |
| SFT (epoch 2) | MATH-500 | 0.489 | 0.652 | 44.3% | 0.874 | 0.558 | 825 | 16.4 |
| SFT (epoch 1) | GSM8K | 0.740 | 0.862 | 16.8% | 0.888 | 0.831 | 622 | 23.5 |
| SFT (epoch 1) | MATH-500 | 0.460 | 0.624 | 47.7% | 0.879 | 0.523 | 852 | 18.8 |

- Mô hình SFT học được định dạng và kiểu suy luận của R1: gần như mọi mẫu tự kết thúc đều đúng `<think>/<answer>`, lời giải dài gấp đôi mô hình nền và có nhiều từ phản tư.
- Trên MATH-500, 44% số mẫu hết 1.024 token khi chưa ra đáp án, nên pass@1 ở giới hạn này thấp hơn mô hình nền. Đây là hạn chế của thiết lập, cần đọc cùng cột "mẫu tự kết thúc" (cột này thiên về bài dễ).
- Epoch 2 hơn epoch 1 khoảng 2,7–2,9 điểm pass@1 trên cả hai bộ (so từng câu trên cùng 500 câu, khoảng tin cậy 95% không chứa 0).

Kết quả gốc: [`results/e3/`](results/e3/) (`sft__*__raw.jsonl`, `summary_table.csv`, 5 biểu đồ); bản epoch 1 ở [`results/e3/epoch1/`](results/e3/epoch1/) để không lẫn vào bảng năm mô hình. Kết quả ở 2.048 token nằm ở mục ngay dưới.

### Đánh giá SFT ở 2.048 token

Cùng cấu hình như trên, chỉ tăng giới hạn sinh lên 2.048 token (notebook [`notebooks/e3_eval_2048_kaggle.ipynb`](notebooks/e3_eval_2048_kaggle.ipynb), kết quả gốc ở [`results_2048/e3/`](results_2048/e3/)). Mô hình nền và GRPO trong bảng vẫn là số ở 1.024 token, để tham chiếu.

| Bộ | Chỉ số | SFT 1.024 | SFT 2.048 | Nền (1.024) | GRPO (1.024) |
|---|---|---:|---:|---:|---:|
| GSM8K | pass@1 | 0.767 | 0.771 | 0.727 | 0.775 |
| GSM8K | cons@4 | 0.862 | 0.864 | 0.826 | 0.824 |
| GSM8K | Bị cắt | 12.8% | 11.9% | 1.3% | 0.2% |
| GSM8K | Token TB | 569 | 693 | 243 | 138 |
| MATH-500 | pass@1 | 0.489 | 0.571 | 0.547 | 0.493 |
| MATH-500 | cons@4 | 0.652 | 0.720 | 0.620 | 0.552 |
| MATH-500 | Bị cắt | 44.2% | 30.0% | 12.4% | 2.8% |
| MATH-500 | Token TB | 825 | 1.172 | 493 | 234 |

- **MATH-500 tăng rõ khi có thêm token.** So từng câu trên cùng 500 câu, SFT ở 2.048 hơn SFT ở 1.024 là 8,2 điểm pass@1 (khoảng tin cậy 95%: 6,8 đến 9,7) và 6,8 điểm cons@4. Giới hạn 1.024 token đúng là nguyên nhân chính khiến SFT thấp ở bảng chính.
- **So với mô hình nền trên MATH-500:** pass@1 hơn 2,4 điểm nhưng khoảng tin cậy chứa 0 (−0,5 đến +5,2); cons@4 hơn 10 điểm (5,8 đến 14,2). So sánh này chưa cùng điều kiện, vì mô hình nền mới chạy ở 1.024 token và cũng có 12,4% mẫu bị cắt.
- **GSM8K gần như không đổi** (+0,4 điểm), vì các mẫu bị cắt ở đây không thiếu chỗ viết mà kẹt trong vòng lặp, ví dụ "Wait, wait, wait. Wait, wait, wait…" đến hết 2.048 token. Trong các mẫu bị cắt ở 2.048 token, 99% trên GSM8K và 89% trên MATH-500 lặp nguyên một đoạn 20 token từ ba lần trở lên. Tập huấn luyện không có lời giải nào kẹt như vậy.
- **Tăng tiếp giới hạn token sẽ không giúp nhiều**, vì phần bị cắt còn lại chủ yếu là vòng lặp.
- **Số "từ phản tư" ở 2.048 token bị thổi phồng** (khoảng 56 từ mỗi mẫu, so với 16–22 ở 1.024) do các vòng lặp "wait"; không nên đọc là mô hình tự kiểm tra nhiều hơn.
- Tỷ lệ đúng trên mẫu tự kết thúc giảm từ 0.874 xuống 0.816 trên MATH-500, vì các mẫu giờ mới kịp viết xong (dài 1.024–2.048 token) thuộc bài khó hơn và chỉ đúng 58%.

### Chặn vòng lặp khi sinh (thí nghiệm phụ)

Mô hình SFT đôi khi kẹt trong vòng lặp ("Wait, wait, wait. Wait, wait, ...") đến hết giới hạn token: ở 2.048 token vẫn còn 12% số mẫu GSM8K và 30% số mẫu MATH-500 bị cắt, và hầu hết các mẫu đó lặp nguyên một đoạn 20 token từ ba lần trở lên. Tập huấn luyện không có vòng lặp nào như vậy; lời giải đúng cũng hiếm khi lặp (dưới 1% trên GSM8K, khoảng 6% trên MATH-500).

`src/eval/run.py` có thêm tùy chọn `--no-repeat-ngram N` (mặc định 0 = tắt): một đoạn N token không được xuất hiện lần thứ ba trong phần mô hình viết ra. Đây là một cách giải mã khác với bảng chính, nên kết quả ghi vào thư mục riêng `results_norepeat/` và báo cáo thành bảng riêng.

```bash
python -m src.eval.run --model base --adapter m1nhch1nh/qwen2.5-math-1.5b-sft-r1 --tag sft_norepeat --limit 500 --no-repeat-ngram 20 --out results_norepeat/main
```

Notebook Kaggle chạy SFT (1.024 và 2.048 token), mô hình nền và hai mô hình GRPO với cùng tùy chọn này: [`notebooks/e3_eval_norepeat_kaggle.ipynb`](notebooks/e3_eval_norepeat_kaggle.ipynb).

### Huấn luyện lại SFT theo hai hướng sửa dữ liệu (thí nghiệm phụ)

Hai đặc điểm của tập `math-r1-2400` khớp với hai kiểu vòng lặp của mô hình SFT: 94% lời giải có từ "wait" (55% mẫu bị cắt trên GSM8K là vòng lặp "Wait, wait, wait…"), và mọi lời giải đều kết thúc trước 900 token (trên MATH-500, 51% vòng lặp bắt đầu sau token thứ 1.024). Hai thí nghiệm dưới đây thử sửa từng đặc điểm; mọi thiết lập khác giữ như `configs/sft.yaml`.

| Hướng | Tập huấn luyện | Config | Khác lần chạy gốc ở |
|---|---|---|---|
| A – ít "wait" | [`m1nhch1nh/math-r1-lowwait-1409`](https://huggingface.co/datasets/m1nhch1nh/math-r1-lowwait-1409): lời giải có tối đa 1 từ "wait" | `configs/sft_lowwait.yaml` | 1.409 bài; 3 epoch (267 bước so với 300) |
| B – lời giải dài | [`m1nhch1nh/math-r1-long-2400`](https://huggingface.co/datasets/m1nhch1nh/math-r1-long-2400): lời giải tới 1.900 token | `configs/sft_long.yaml` | `max_len` 2.048; lô 2 × tích lũy 8 |

```bash
python data/prepare_dataset.py --name math_r1_lowwait --max_wait 1
python data/prepare_dataset.py --name math_r1_long --max_target_tokens 1900 --max_total_tokens 2048
python src/sft/train_sft.py --config configs/sft_lowwait.yaml --hub_repo <user>/<adapter>
python src/sft/train_sft.py --config configs/sft_long.yaml --hub_repo <user>/<adapter>
```

Notebook Kaggle huấn luyện rồi đánh giá bằng cấu hình bảng chính; đặt `DIRECTION` là `"A"` hoặc `"B"` để mỗi phiên Kaggle chạy một hướng trên cả hai GPU, hoặc `"both"` để chạy cả hai trong một phiên: [`notebooks/e3_sft_v2_kaggle.ipynb`](notebooks/e3_sft_v2_kaggle.ipynb). Kết quả ghi vào [`results_sftv2/`](results_sftv2/). Hai mô hình này học trên tập khác với GRPO nên không thay hàng SFT trong bảng năm mô hình.

**Kết quả hai hướng SFT v2** — Hướng A adapter [`m1nhch1nh/qwen2.5-math-1.5b-sft-r1-lowwait`](https://huggingface.co/m1nhch1nh/qwen2.5-math-1.5b-sft-r1-lowwait) (**0.92 giờ GPU**, VRAM 11.24 GB, loss `1.0188 → 0.4724`); Hướng B adapter [`m1nhch1nh/qwen2.5-math-1.5b-sft-r1-long`](https://huggingface.co/m1nhch1nh/qwen2.5-math-1.5b-sft-r1-long) (**1.76 giờ GPU**, VRAM 11.25 GB, loss `1.0280 → 0.6096`):

| Mô hình | Bộ | pass@1 | cons@4 | Bị cắt | Lặp (10-từ ≥3×) | Đúng định dạng | Token TB | Từ phản tư |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SFT gốc (1.024) | GSM8K | 0.767 | 0.862 | 12.8% | 11.1% | 0.872 | 569 | 21.6 |
| **Hướng A – ít "wait" (1.024)** | GSM8K | **0.816** | **0.870** | **2.0%** | **1.1%** | **0.980** | 475 | 3.4 |
| Hướng B – lời giải dài (1.024) | GSM8K | 0.771 | 0.866 | 15.2% | 10.8% | 0.848 | 591 | 8.8 |
| SFT gốc (1.024) | MATH-500 | 0.489 | 0.652 | 44.3% | 15.2% | 0.558 | 825 | 16.4 |
| **Hướng A – ít "wait" (1.024)** | MATH-500 | **0.552** | **0.672** | **32.3%** | **6.2%** | **0.677** | 762 | 5.0 |
| Hướng B – lời giải dài (1.024) | MATH-500 | 0.404 | 0.538 | 56.9% | 15.7% | 0.431 | 866 | 11.0 |
| SFT gốc (2.048) | GSM8K | 0.771 | 0.864 | 12.0% | 13.5% | 0.880 | 693 | 55.6 |
| **Hướng A – ít "wait" (2.048)** | GSM8K | **0.818** | 0.874 | **1.2%** | **1.6%** | **0.989** | 489 | 3.6 |
| Hướng B – lời giải dài (2.048) | GSM8K | 0.799 | **0.882** | 10.1% | 13.8% | 0.899 | 708 | 16.5 |
| SFT gốc (2.048) | MATH-500 | 0.571 | 0.720 | 30.1% | 28.7% | 0.699 | 1.172 | 56.6 |
| **Hướng A – ít "wait" (2.048)** | MATH-500 | **0.637** | **0.734** | **12.3%** | **11.3%** | **0.870** | 952 | 6.4 |
| Hướng B – lời giải dài (2.048) | MATH-500 | 0.555 | 0.684 | 37.0% | 32.8% | 0.629 | 1.319 | 22.9 |

- **Thí nghiệm đối chứng A vs B khẳng định thủ phạm gây vòng lặp là mật độ từ "wait", không phải thiếu dữ liệu dài:** Hướng B không giảm được tỷ lệ lặp (GSM8K 10.8% / 13.8%, MATH-500 15.7% / 32.8%), lại khiến mô hình viết dài hơn nên bị cắt nặng hơn (56.9% ở 1.024 token, tụt `-8.5` điểm MATH-500 so với SFT gốc) dù tốn gần gấp đôi GPU (`1.76h` so với `0.92h`).
- **Hướng A (ít "wait") thắng áp đảo trên mọi mặt trận:** so từng câu trên cùng 500 câu (CI 95%), `sft_lowwait` vượt SFT gốc **`+4.9`** `[+3.0, +6.8]` (GSM8K) và **`+6.4`** `[+4.3, +8.4]` (MATH-500) ở 1.024 token; vượt Hướng B tới **`+14.9`** (MATH-500 @ 1.024) và **`+8.3`** (MATH-500 @ 2.048). Tỷ lệ lặp giảm tới 10 lần (GSM8K `11.1% → 1.1%`) và số từ phản tư trở về mức thực chất (`3.4–6.4`).
- **Hiệu quả dữ liệu và chi phí:** chỉ dùng 1.409 bài (ít hơn 41% so với 2.400) và **0.92 giờ GPU**, nhưng ngay ở 1.024 token đã vượt cả mô hình nền (`0.727` / `0.547`) lẫn GRPO (`0.775` / `0.493`, 7.41 giờ GPU).

### Kết hợp SFT ít "wait" + GRPO (pipeline DeepSeek-R1 thu nhỏ)

Kiểm chứng pipeline chuẩn của bài báo DeepSeek-R1 (*Cold-Start SFT → GRPO*): tiếp tục chạy **100 bước GRPO** trên nền adapter [`m1nhch1nh/qwen2.5-math-1.5b-sft-r1-lowwait`](https://huggingface.co/m1nhch1nh/qwen2.5-math-1.5b-sft-r1-lowwait) với tập `m1nhch1nh/math-unfiltered-2400`, giảm trọng số thưởng format xuống `0.1`, `max_completion_length = 1.024`, `lr = 5e-6`, `beta = 0.0` (config [`configs/e2_sft_grpo.yaml`](configs/e2_sft_grpo.yaml), notebook [`notebooks/e2_grpo_v3_kaggle.ipynb`](notebooks/e2_grpo_v3_kaggle.ipynb)).

- **Adapter:** [`LeSinh666/qwen2.5-math-1.5b-sft-grpo`](https://huggingface.co/LeSinh666/qwen2.5-math-1.5b-sft-grpo) (thư mục `final/`)
- **Thời gian huấn luyện:** 3.67 giờ GPU T4 (VRAM đỉnh 5.01 GB); tổng cả 2 giai đoạn SFT + GRPO là **4.59 giờ GPU** (rẻ hơn 1 mình GRPO thuần 7.41 giờ)
- **Kết quả gốc (500 câu, 1.024 token):** [`results_grpo_v3/`](results_grpo_v3/)

| Mô hình (@ 1.024 token) | Giờ GPU | GSM8K pass@1 | GSM8K cons@4 | GSM8K Format | MATH-500 pass@1 | MATH-500 cons@4 | MATH-500 Format | Bị cắt (MATH) | Token TB (MATH) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B (nền) | — | 0.727 | 0.826 | 0.102 | 0.547 | 0.620 | 0.034 | 12.4% | 493 |
| GRPO (E2 chính) | 7.41 | 0.775 | 0.824 | 0.979 | 0.493 | 0.552 | 0.913 | 2.8% | 234 |
| SFT gốc (E3 chính) | 1.12 | 0.767 | 0.862 | 0.872 | 0.489 | 0.652 | 0.558 | 44.3% | 825 |
| SFT ít "wait" (Hướng A) | 0.92 | 0.816 | 0.870 | 0.980 | 0.552 | 0.672 | 0.677 | 32.3% | 762 |
| **SFT ít "wait" + GRPO** | **4.59** | **0.823** | **0.874** | **0.992** | **0.624** | **0.720** | **0.811** | **18.8%** | **648** |

- **Cải thiện mạnh nhất trên bài khó ngay ở 1.024 token:** so từng câu trên cùng 500 câu (CI 95%), `sft_grpo` vượt `sft_lowwait` **`+7.2`** `[+5.2, +9.3]` (MATH-500 `pass@1`) và **`+4.8`** `[+1.6, +8.2]` (`cons@4`); vượt `GRPO` chính **`+13.1`** `[+10.3, +16.0]` (`cons@4`: **`+16.8`**); vượt `SFT` gốc **`+13.6`** `[+11.4, +15.8]`.
- **Nén suy luận thông minh thay vì viết cụt:** độ dài trung bình trên MATH-500 rút gọn từ `762 → 648` token (không co ngắn quá mức như GRPO từ base `234` token), giúp tỷ lệ bị cắt giảm gần một nửa (`32.3% → 18.8%`), tỷ lệ lặp còn `0.7%` (GSM8K) và `5.2%` (MATH-500), đúng định dạng đạt `99.2%` (GSM8K) và `81.1%` (MATH-500).

## Kết quả

_Bảng so sánh năm mô hình (mô hình nền, R1-Distill-Qwen-1.5B, GRPO, GRPO không format, SFT) trên GSM8K và MATH-500, kèm giờ GPU và số mẫu huấn luyện. Sinh bằng `src/analysis/`._

_Cấu hình chung: 500 câu mỗi bộ, 4 mẫu mỗi câu, T=0.6, top-p 0.95, tối đa 1.024 token. Các hàng E1, gồm R1 v3, được chấm bằng `src/eval/metrics.py` của nhánh `main`; các chỉ số E1 của R1 được lấy từ kết quả Kaggle v3. "Độ dài TB" và "Đúng định dạng" là trung bình của hai bộ. Bảng đầy đủ (khoảng tin cậy, tỷ lệ bị cắt, từ phản tư): [`results/summary_table.csv`](results/summary_table.csv). Biểu đồ E1 mới nhất: [`results/e1/`](results/e1/); biểu đồ gộp nhiều mô hình trong [`results/figures/`](results/figures/) chưa được tạo lại sau khi bổ sung R1 v3._

| Mô hình | GSM8K pass@1 | GSM8K cons@4 | MATH-500 pass@1 | MATH-500 cons@4 | Độ dài TB | Đúng định dạng | Giờ GPU |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Math-1.5B (nền) | 0.727 | 0.826 | 0.547 | 0.620 | 368 | 0.068 | — |
| DeepSeek-R1-Distill-Qwen-1.5B | 0.284 | 0.502 | 0.038 | 0.070 | 993 | 0.000 | — |
| GRPO (E2) | 0.775 | 0.824 | 0.493 | 0.552 | 186 | 0.946 | 7.41 |
| GRPO không format (E2) | 0.738 | 0.812 | 0.471 | 0.564 | 237 | 0.882 | 7.85 |
| SFT (E3) | 0.767 | 0.862 | 0.489 | 0.652 | 697 | 0.715 | 1.12 |

### Vì sao GRPO và SFT thấp hơn mô hình nền trên MATH-500

Trên GSM8K cả GRPO và SFT đều hơn mô hình nền, nhưng trên MATH-500 cả hai thấp hơn khoảng 5–6 điểm pass@1. Hai mô hình thua vì hai lý do khác nhau. Các số dưới đây tính lại từ những câu trả lời đã lưu (`*__math500__raw.jsonl`), 2.000 mẫu mỗi mô hình.

| Mô hình | Đúng | Sai, đã viết xong | Bị cắt ở 1.024 token | Token TB |
|---|---:|---:|---:|---:|
| Qwen2.5-Math-1.5B (nền) | 0.547 | 0.337 | 0.116 | 493 |
| GRPO | 0.493 | 0.479 | 0.028 | 234 |
| GRPO không format | 0.471 | 0.467 | 0.062 | 309 |
| SFT | 0.488 | 0.070 | 0.442 | 825 |

- **SFT hết token trước khi ra đáp án.** Chỉ 7% số mẫu viết xong mà sai; 44% bị cắt ở 1.024 token. SFT học kiểu suy luận dài của R1 nên bài khó không kịp kết thúc. Trên các mẫu tự kết thúc, SFT đúng 87%.
- **GRPO viết quá ngắn ở bài khó.** GRPO gần như không bị cắt và đúng định dạng 91%, nhưng 48% số mẫu viết xong mà sai. Ở những câu mô hình nền đúng còn GRPO sai, GRPO viết trung bình 232 token, mô hình nền viết 529.

Chia 500 câu thành bốn nhóm bằng nhau theo độ dài lời giải của mô hình nền (thước đo gần đúng cho độ khó), mỗi ô là pass@1 và token trung bình:

| Nhóm | Nền | GRPO | SFT |
|---|---|---|---|
| 1 (dễ nhất) | 0.716 (212) | 0.736 (132) | 0.778 (650) |
| 2 | 0.648 (358) | 0.618 (169) | 0.624 (772) |
| 3 | 0.532 (543) | 0.424 (216) | 0.426 (887) |
| 4 (khó nhất) | 0.292 (860) | 0.194 (417) | 0.126 (990) |

Ở nhóm dễ nhất, GRPO và SFT đều hơn mô hình nền, khớp với kết quả GSM8K. Khoảng cách chỉ xuất hiện ở hai nhóm khó. Theo chủ đề, SFT hơn mô hình nền ở algebra (0.704 so với 0.663), prealgebra và geometry, và thua nhiều nhất ở intermediate algebra (0.229 so với 0.407).

Giải thích của nhóm cho việc GRPO viết ngắn (suy ra từ log huấn luyện, chưa có thí nghiệm kiểm chứng riêng):

- Tập huấn luyện chỉ giữ bài có lời giải ngắn (tổng tối đa 1.024 token) nên thiên về bài dễ, và GRPO sinh tối đa 768 token khi huấn luyện.
- Phần thưởng chỉ gồm đúng/sai và định dạng, nên lời giải ngắn gọn là cách dễ nhất để được thưởng. Độ dài trung bình giảm từ 329 xuống 195 token trong 300 bước.
- 300 bước là ít so với bài báo gốc, nơi độ dài suy luận của R1-Zero chỉ tăng dần sau hàng nghìn bước.

Kết luận ở quy mô này: GRPO và SFT cải thiện bài dễ nhưng chưa cải thiện bài khó. SFT bị giới hạn bởi 1.024 token; GRPO bị giới hạn bởi dữ liệu dễ và số bước ít. Lần đánh giá SFT ở 2.048 token (mục "Đánh giá SFT ở 2.048 token") xác nhận nhận định về SFT: pass@1 trên MATH-500 tăng từ 0.489 lên 0.571.

## Demo

Notebook [`notebooks/demo.ipynb`](notebooks/demo.ipynb) hiển thị và so sánh lời giải của các mô hình (**Qwen nền**, **GRPO**, **SFT gốc**, **SFT ít "wait"** và **SFT + GRPO**) cạnh nhau trên cùng một câu hỏi:
- **Chế độ có sẵn kết quả (offline, không cần GPU):** đọc [`results/demo_cache.json`](results/demo_cache.json) (trích trực tiếp từ các file đánh giá thật trên GSM8K và MATH-500) và in sẵn đầu ra ngay trong notebook để dự phòng lúc thuyết trình.
- **Chế độ chạy trực tiếp trên Kaggle (GPU T4, bật Internet):** nhập bất kỳ đề toán nào vào biến `CUSTOM_PROBLEM` và đặt `RUN_LIVE = True` để sinh lời giải mới trực tiếp từ các adapter trên Hugging Face Hub.

## Quy ước làm việc

- Mỗi người làm trên nhánh riêng (`sv1`, `sv2`, `sv3`) và gộp vào `main` qua Pull Request. SV1 duyệt SV2, SV2 duyệt SV3, SV3 duyệt SV1.
- Tin nhắn commit dạng `feat(eval): ...`, `fix(rl): ...`, `exp(e3): ...`.
- Không đẩy checkpoint, dữ liệu lớn hay token lên GitHub; dùng Hugging Face Hub và ghi link ở đây.

## Tài liệu tham khảo và bài báo liên quan

**Bài báo gốc được tái lập:**
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).

**Thuật toán, mô hình nền và phương pháp suy luận:**
- Shao, Z., Wang, P., Zhu, Q., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (giới thiệu thuật toán GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- Yang, A., Zhang, B., Hui, B., et al. (2024). *Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement* (mô hình nền `Qwen2.5-Math-1.5B`). [arXiv:2409.12122](https://arxiv.org/abs/2409.12122).
- Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Wang, X., Wei, J., Schuurmans, D., et al. (2022). *Self-Consistency Improves Chain of Thought Reasoning in Language Models* (cơ sở cho chỉ số `cons@k`). [arXiv:2203.11171](https://arxiv.org/abs/2203.11171).

**Bộ dữ liệu đánh giá và nguồn chưng cất:**
- Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). *Training Verifiers to Solve Math Word Problems* (bộ GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Hendrycks, D., Burns, C., Kadavath, S., et al. (2021). *Measuring Mathematical Problem Solving With the MATH Dataset* (bộ MATH). [arXiv:2103.03874](https://arxiv.org/abs/2103.03874).
- Lightman, H., Kosaraju, V., Burda, Y., et al. (2023). *Let's Verify Step by Step* (nguồn tập kiểm thử MATH-500). [arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
- Raschka, S. (2025). *`rasbt/math_distill` — DeepSeek-R1 MATH Training Trajectories* (Apache-2.0). [Hugging Face](https://huggingface.co/datasets/rasbt/math_distill).

**Các công trình tái lập và mở rộng liên quan:**
- Muennighoff, N., Yang, Z., Shi, W., et al. (2025). *s1: Simple test-time scaling* (SFT trên tập nhỏ kết hợp ngân sách suy luận). [arXiv:2501.19393](https://arxiv.org/abs/2501.19393).
- Hugging Face (2025). *Open-R1: A fully open reproduction of DeepSeek-R1*. [GitHub](https://github.com/huggingface/open-r1).
- Pan, J., Zhang, J., Wang, X., et al. (2025). *TinyZero: Clean, minimal, accessible reproduction of DeepSeek R1-Zero*. [GitHub](https://github.com/Jiayi-Pan/TinyZero).

```bibtex
@article{deepseekai2025r1,
  title   = {DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning},
  author  = {DeepSeek-AI},
  journal = {arXiv preprint arXiv:2501.12948},
  year    = {2025}
}
```

