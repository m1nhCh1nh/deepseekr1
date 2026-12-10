# Ghi chú chạy thử E3 (SFT) trên Kaggle

Ngày: 10/12/2026 · Phần cứng: Kaggle Tesla T4 (15.36 GB VRAM, dùng 1 GPU) · PyTorch 2.11.0+cu130.

## 1. Sự cố và điều chỉnh so với cấu hình ban đầu

1. **Xung đột thư viện trên Kaggle:** `peft` bản mới không tương thích với `torchao 0.10.0` cài sẵn trên Kaggle (`ImportError`). Cách xử lý: gỡ `torchao` trong notebook vì SFT không dùng thư viện này (commit `5a2bd69`).
2. **Hết VRAM (`CUDA out of memory`):** cấu hình ban đầu nạp mô hình nền ở `fp32` (~6 GB) và tắt `gradient_checkpointing` đã chạm trần 14.51/14.56 GiB ngay ở bước đầu tiên với lô 4 × 1.024 token.
3. **Điều chỉnh (commit `18a5242`):**
   - Nạp trọng số nền bị đóng băng ở `fp16` (~3 GB), giữ trọng số LoRA huấn luyện ở `fp32` cho `GradScaler`.
   - Bật `gradient_checkpointing: true` mặc định trong `configs/sft.yaml`.
   - Giữ nguyên kích thước lô hiệu dụng 16 (`batch_size=4`, `grad_accum=4`) và toàn bộ siêu tham số LoRA/learning rate theo kế hoạch.

## 2. Kết quả chạy thử (100 mẫu, 1 epoch)

- Commit: `18a5242ff089d2e9e078fb82309ab3335949f53a`
- Dataset: `m1nhch1nh/math-r1-2400` (`max_samples=100`, `n_truncated=0`)
- Tham số huấn luyện: 18,464,768 / 1,562,179,072 (1.182%)
- Số bước cập nhật: 7 bước · Loss cuối: `1.0082`
- Tốc độ: **11.0 s/bước** (tổng 77.6 s ≈ 1.3 phút, 0.022 giờ GPU)
- **VRAM đỉnh: 11.24 GB** / 15.36 GB (dư ~4.1 GB, an toàn cho chạy chính)
- Ước tính bản chính (2.400 mẫu × 2 epoch = 300 bước): ~55 phút huấn luyện (tổng ~1 giờ tính cả tải mô hình, preview và đẩy Hub), nằm gọn trong mức 2 giờ của kế hoạch.
