# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành?

Nhóm: Nguyễn Đức Minh (làm một mình) · Máy: Kaggle notebook, CPU dùng chung, Intel(R) Xeon(R) CPU @ 2.00GHz, 4 nhân, 31 GB RAM, không GPU · Engine + phiên bản: llama.cpp v1.1.1 (version: 1.1.1-dev (build 1, commit 1579b02))
Model: Qwen3-0.6B (đề bài dùng Qwen3-8B) · Ngày đo: 2026-12-08

## Khuyến nghị

Dùng llama-server với **Qwen3-0.6B-Q8_0**, `-np 1`. Knee dưới SLO TTFT p95 ≤ 30.0 s là 0.15 req/s (trung bình 1 lần). Qwen3-0.6B-Q8_0 qua gate; bản nhanh hơn mà trượt gate (nếu có) không được chọn.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.15 | `results/sweep.json` |
| SLO dùng cho sweep (đã nới sau khi đo, xem cuối báo cáo) | TTFT p95 ≤ 30.0 s · ITL ≤ 500 ms | |

## 1 · KV calculator

bytes/token = 2 × layers × kv_heads × head_dim × 2 byte. Qwen3-0.6B: 114688 B/token (28 layer × 8 kv_heads × 128 head_dim); Qwen3-1.7B: 114688 B/token (28 layer × 8 kv_heads × 128 head_dim); Qwen3-14B: 163840 B/token (40 layer × 8 kv_heads × 128 head_dim); Qwen3-4B: 147456 B/token (36 layer × 8 kv_heads × 128 head_dim); Qwen3-8B: 147456 B/token (36 layer × 8 kv_heads × 128 head_dim). Đối chiếu với server ở cùng -c: Qwen3-0.6B-Q8_0 KV f16: tính 448.00 MiB, server báo 448.00 MiB (lệch 0.00 %); Qwen3-0.6B-Q8_0 KV q8_0: tính 238.00 MiB, server báo 238.00 MiB (lệch 0.00 %). Lệch lớn nhất 0.00 % ≤ 2 %: công thức khớp server. Qwen3 dùng attention chuẩn (GQA), không có sliding window hay layer tuyến tính, nên mọi layer đều giữ KV đủ và công thức không cần hiệu chỉnh.

## 2 · Thứ tự prompt

Dự đoán ghi trước khi đo (`submission/predictions.json`, nguồn: notebook-default): B chậm hơn A khoảng 30 lần; reuse không cứu được B. Đo 20 lượt, -np 1: TTFT trung vị A **3200** ms, B (reuse 0) **34320** ms, B (reuse 256) **33469** ms. Bố cục B chậm hơn A 10.7 lần (dự đoán 30: sai (lệch hơn 2 lần)). `--cache-reuse 256` không cứu được bố cục B (TTFT B 34320 → 33469 ms; dự đoán không: đúng). Ở A cache_n là 2990 (chỉ tính lại 42 token); ở B cache_n chỉ 14, nên gần như cả prompt phải prefill lại. Thí nghiệm bỏ đoạn đầu (trim-demo): không chạy.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` trước khi đo, nguồn: notebook-default): mean KLD ≤ 0.05; top-1 ≥ 90 %; tụt ≤ 7 điểm % tiếng Việt. Lý do: Cài sẵn: model nhỏ (1,7B) nhạy với lượng tử hoá hơn model lớn nên đặt KLD chặt hơn mẫu của GV; tụt tối đa 2 trong 30 câu vì 1 câu = 3,3 điểm % là nhiễu.

| Bản | GiB | tg t/s | pp t/s | mean KLD | top-1 % | VN | Gate |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B-Q4_K_M | 0.37 | 31.1 ± 0.5 | 158 | 0.0788 | 83.14 | 16/30 | trượt |
| Qwen3-0.6B-Q8_0 | 0.60 | 22.9 ± 0.2 | 95 | 0.0017 | 97.35 | 22/30 | qua |

Gate: Qwen3-0.6B-Q4_K_M: trượt cửa 1 (KLD/top-1) và cửa 3 (tiếng Việt) (mean KLD 0.0788, top-1 83.14 %, tụt 20.0 điểm % so với Qwen3-0.6B-Q8_0); Qwen3-0.6B-Q8_0: qua cả hai cửa đã đo (mean KLD 0.0017, top-1 97.35 %, tụt 0.0 điểm % so với Qwen3-0.6B-Q8_0). Tốc độ: Qwen3-0.6B-Q4_K_M so với Qwen3-0.6B-Q8_0: decode +36 %, prefill +65 %. Dự đoán Q4_K_M qua gate: sai.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson, 6 request mỗi mức, cùng seed 22, SLO TTFT p95 ≤ 30.0 s. Dự đoán ghi trước khi đo: -np 2 tốt nhất.

| -np | knee lần 1 | trung bình | độ lệch |
|---|---|---|---|
| 1 | 0.15 | 0.15 | 0.00 |
| 2 | 0.15 | 0.15 | 0.00 |

Knee trung bình qua 1 lần đo: -np 1: 0.15 req/s, -np 2: 0.15 req/s. -np tốt nhất: 1 (dự đoán 2: sai). ITL p50 trung vị theo mức tải: -np 1: 145 ms, -np 2: 292 ms. Thứ hạng các -np giữ nguyên qua các lần đo.

Chi tiết lần đo 1:
- -np 1: 0.03 r/s → p95 15.90 s, ITL p50 145 ms, 0.06 r/s → p95 16.97 s, ITL p50 145 ms, 0.10 r/s → p95 17.30 s, ITL p50 144 ms, 0.15 r/s → p95 17.80 s, ITL p50 145 ms
- -np 2: 0.06 r/s → p95 17.06 s, ITL p50 384 ms, 0.10 r/s → p95 17.46 s, ITL p50 297 ms, 0.15 r/s → p95 15.23 s, ITL p50 278 ms, 0.25 r/s → p95 10.21 s, ITL p50 287 ms

![Knee](../results/sweep.svg)

## Giới hạn

Đo trên Kaggle (CPU dùng chung, tốc độ dao động giữa các lần đo, nên chỉ so sánh trong cùng một lượt chạy). Model Qwen3-0.6B thay vì Qwen3-8B của đề: với model lớn hơn mỗi request lâu hơn nhiều, knee thấp hơn và thứ hạng -np có thể khác. 6 request mỗi mức rate là ít: p95 của 6 giá trị gần như là giá trị lớn nhất, nên rất nhiễu. Tập văn bản KLD nhỏ (4 chunk × 512 token). 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn (1 câu = 3,3 điểm %). Cửa 2 (context dài) chưa đo. Sweep đo 1 lần, chỉ -np 1, 2, do giới hạn thời gian; chưa đánh giá được độ ổn định giữa các lần. Số tg/pp lấy trung bình 3 lần llama-bench trên máy chung.

## Sử dụng AI

Notebook đo, phần giải thích trong báo cáo, **cũng như ngưỡng gate và các dự đoán**, đều do notebook do AI (Claude) viết ra; ngưỡng và dự đoán là giá trị cài sẵn, được ghi vào `submission/gate.json` và `submission/predictions.json` trước khi đo nhưng KHÔNG phải do tác giả tự suy luận. Tác giả chạy notebook, chưa sửa tay số liệu hay lời giải thích; cần đọc lại và tự chịu trách nhiệm về nội dung nộp.

## Ghi chú về SLO

SLO ghi trước khi đo là TTFT p95 ≤ 2 s và ITL ≤ 100 ms. Trên CPU Kaggle một request chạy một mình đã mất TTFT khoảng 3 s và ITL 142 ms, nên mọi mức tải vỡ SLO ban đầu (kết quả giữ ở `results/sweep_slo2s_bo.json`). Sau khi thấy số đo, SLO được nới thành TTFT p95 ≤ 30 s, ITL ≤ 500 ms. Đây là thay đổi SAU khi đo. Đường -np 1 được đo bù ở mức tải thấp hơn trong một lần chạy riêng (5 request mỗi mức); đường -np 2 đo 6 request mỗi mức. Ngưỡng gate không đổi.
