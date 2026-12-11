# Tổng hợp & Đánh giá Kết quả Thực nghiệm `enhanced-simple` (`GalleryContext`)

> Tài liệu tổng hợp toàn bộ kết quả thực nghiệm từ 5 notebook Kaggle (`00` → `04`), gồm **15 gói embedding `.pt`** và **81 lượt chạy GPU T4** (cộng thêm 16 lượt chạy đối chiếu trên CPU ở Phần 1).

---

## 1. Thiết lập thực nghiệm chuẩn

- **Kiến trúc `enhanced-simple` (`GalleryContext`)**:
  - **(a) Feature Noise**: L2-norm + nhiễu Gaussian $\sigma = 0.01$ khi train (`--rerank_feat_noise 0.01`).
  - **(b) Modality Type Embedding**: phân biệt token Text (`0`) và Image (`1`).
  - **(c) Rank Embedding**: mã hóa thứ hạng ban đầu $1 \dots K$ kết hợp *whole-sequence rank dropout* ($p = 0.5$) để tránh học vẹt theo hạng top-1.
  - **(d) Transformer Encoder**: 1 lớp Pre-LN Transformer ($d = 512$, 8 heads, FFN $1024$, GELU, dropout $0.3$) + lớp chiếu `out_proj` khởi tạo gần đơn vị (`eye`).
  - **Tổng tham số**: **`2,374,144` (~2.37M)** khi `K=10, branch_mode=global_only`.
- **Cấu hình huấn luyện Plug-and-Play (`train_embeddings.py`)**:
  - Backbone đóng băng hoàn toàn; chỉ train `GalleryContext` trên các file `.pt` đã xuất (fp16 L2-normalized).
  - `batch_size = 256`, `num_epoch = 20`, `warmup_epochs = 2`, `AdamW`, `lr = 4e-5` (`lr_factor = 5`), `weight_decay = 1e-3`, `rerank_temperature = 0.07`, `label_smoothing = 0.05`.
  - Độ dài ngữ cảnh chuẩn: `K = 10`, hệ số trộn mặc định lúc chọn `best.pth`: `α = 0.2` theo công thức $s_{\text{final}} = \alpha \cdot s_{\text{base}} + (1 - \alpha) \cdot s_{\text{ctx}}$, kèm **Alpha Sweep** $\alpha \in [0.0, 1.0]$ bước `0.1`.
  - **Dual-branch (`RDE`, `ITSELF`)**: dùng `branch_mode = global_only` để giữ đúng `2.37M` tham số đồng nhất trên cả 5 baseline, trong khi điểm `base_similarity` vẫn tính đầy đủ từ 2 nhánh chính thức (`BGE + TSE` cho `RDE`, `global + grab` cho `ITSELF`).

---

## 2. Tóm tắt nổi bật (Executive Summary)

1. **Ablation Study ($2^4 = 16$ cấu hình — Phần 1)**: Mô hình đầy đủ **`a+b+c+d`** đứng #1 về `Gal Best R@1` trên GPU (**`62.800%`**, `+2.500%` so với Base `60.300%`) và đạt `mAP = 49.707%` (`+2.527%`). Phát hiện quan trọng nhất là **hiệu ứng cộng hưởng `c + d` (Rank Embed + Transformer)**: toàn bộ 12 cấu hình thiếu `c+d` đều bị chặn trần quanh `mAP ~47.85–48.21%`, trong khi cả 4 cấu hình có `c+d` (`cd, acd, bcd, abcd`) đều vọt lên **`mAP 49.71–49.93% (+2.53% → +2.75%)`**.
2. **Phân tích Top-K (Phần 2)**: `K=10` đạt **R@1 cao nhất (`62.800%`, `+2.500%`)** với độ trễ siêu nhẹ (`0.020 ms/query`). Mở rộng `K=20/50` đánh đổi nhẹ R@1 để đẩy `R@10` lên `89.05%–89.15%` và `mAP` lên tới **`51.637% (+4.457%)`**. Ngược lại, `K=256` làm suy giảm mạnh hiệu năng do nhiễu easy negatives, còn `eval_all (K=1000)` chậm gấp **129×** (`2.578 ms/q`) nhưng không vượt được đỉnh của `K=10` hay `K=50`.
3. **Bảng chính 5 Baseline × 3 Dataset (15 Run — Phần 3)**:
   - Thắng **`15/15` kịch bản về `mAP`** (trung bình **`+2.348%`**, nổi bật nhất trên `CUHK-PEDES` tăng đồng loạt **`+3.597% → +3.967% mAP`** và **`+6.109% → +6.521% mINP`**).
   - Thắng **`11/15` về `R@1` tại `α=0.2` cố định** (trung bình `+0.524%`) và **`14/15` sau Alpha Sweep** (trung bình **`+0.670%`**). Baseline mạnh hơn (`RDE`, `ITSELF`) có $\alpha$ tối ưu dịch lên `0.4–0.9`.
4. **Cross-Dataset Generalization (`4A` / `4B` / `4C` — Phần 4)**:
   - **4A (True Zero-Shot)**: Thắng **`6/6` hướng về mAP** và **`5/6` hướng về R@1** ngay ở `α=0.2` (**`6/6` sau sweep**), mức tăng mạnh nhất khi domain shift nặng: `RSTP→ICFG` (`+2.781% R@1`) và `ICFG→CUHK` (`+2.762% R@1`, `+1.438% mAP`).
   - **4B (Reranker Transfer Only)**: Dù bị lệch không gian đặc trưng (`Backbone B ≠ Reranker A`) làm giảm nhẹ R@1 ở `α=0.2`, sau sweep đạt `≥ Base R@1` ở **`30/30` cặp** và tăng `mAP` ở **`30/30` cặp** (lên tới `+2.559%` ở `ITSELF CUHK→RSTP`). Đối chiếu `4A` vs `4B` chứng minh reranker thực sự khai thác hình học không gian đặc trưng của backbone đi kèm.
   - **4C (Lightweight Post-Hoc Adaptation — `2.37M` params)**: Đóng băng hoàn toàn backbone `IRRA` (~150M) và chỉ train nhẹ `GalleryContext` trên tập train miền đích `RSTPReid`: **`CUHK→RSTP`** nhảy từ `53.30% → 58.75% (+5.45% R@1)`, **`ICFG→RSTP`** nhảy từ `45.30% → 59.30% (+14.00% R@1, +5.25% mAP)` — **thu hẹp ~93% khoảng cách với full fine-tuning `150M` params (`60.30%`)**.

---

## 3. Phần 0 (`00-output`): Xuất Embedding `.pt`, LR Sweep & Chọn `branch_mode`

### 3.1. Kho embedding `.pt` đã xuất (15/15 file)

| Baseline | Nguồn checkpoint | Input Branches (`base_similarity`) | `RSTPReid` | `CUHK-PEDES` | `ICFG-PEDES` |
|---|---|---|---:|---:|---:|
| `clip` | Kaggle `clip-irra-*` | `512-d` | 60.4 MB | 115.0 MB | 112.5 MB |
| `irra` | Kaggle `irra-bs64-ckpt` | `512-d` | 60.4 MB | 115.0 MB | 112.5 MB |
| `dm_adapter` | Kaggle `tbps-dm-adapter-checkpoints` | `512-d` | 60.4 MB | 115.0 MB | 112.5 MB |
| `rde` | Kaggle `tbps-rde-checkpoints` | `BGE 512-d` + `TSE 1024-d` (`aux=0.5`) | 180.2 MB | 343.1 MB | 335.9 MB |
| `itself` | HuggingFace `GenAI4ELab/itself-*` | `global 512-d` + `grab 4096-d` | 539.7 MB | 1,027.7 MB | 1,005.8 MB |

### 3.2. Kết quả LR Sweep (`IRRA + RSTPReid`) & Branch Mode (`RDE + RSTPReid`)

| Run | Base R@1 | Base mAP | Params | Gal Best R@1 (ep) | ΔR@1 | Gal Best mAP (ep) | ΔmAP | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) | `ms/q` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `p0_irra_lr_2e-5` | 60.300 | 47.180 | 2,374,144 | 62.600 (4) | +2.300 | 48.737 (20) | +1.557 | 62.900 (`0.00`) | 48.123 (`0.40`) | 0.020 |
| **`p0_irra_lr_4e-5`** | **60.300** | **47.180** | **2,374,144** | **62.800 (4)** | **+2.500** | **49.707 (16)** | **+2.527** | **62.800 (`0.00`)** | **48.247 (`0.20`)** | **0.019** |
| `p0_irra_lr_6e-5` | 60.300 | 47.180 | 2,374,144 | 62.500 (3) | +2.200 | 49.945 (13) | +2.765 | 62.500 (`0.20`) | 48.202 (`0.20`) | 0.019 |
| `p0_rde_concat_proj` | 65.200 | 50.887 | 3,161,088 | 64.250 (1) | -0.950 | 53.307 (18) | +2.420 | 65.200 (`1.00`) | 50.978 (`0.80`) | 0.026 |
| **`p0_rde_global_only`** | **65.200** | **50.887** | **2,374,144** | **64.800 (13)** | **-0.400** | **53.197 (20)** | **+2.310** | **65.200 (`1.00`)** | **53.129 (`0.20`)** | **0.020** |

**Nhận xét**:
- **`lr = 4e-5`** đạt cân bằng tốt nhất: đỉnh `Gal Best R@1` cao nhất (`62.800%`, `+2.500%`) và `mAP` cao (`49.707%`).
- **`branch_mode = global_only`** vượt trội so với `concat_proj` về độ ổn định: `concat_proj` trên RDE (`1536 → 512`, `3.16M` params) bị overfit sớm khiến `best.pth` dừng ngay **epoch 1** (`mAP` chỉ `50.978%`), trong khi `global_only` hội tụ ổn định đến **epoch 13**, giữ `Sweep mAP` đạt **`53.129% (+2.242%)`**, bảo toàn cấu trúc `2.37M` tham số đồng nhất và tránh phình tham số `4608 → 512` trên `ITSELF`.

---

## 4. Phần 1 (`01-output-gpu` & đối chiếu `01-output-cpu`): Component Ablation Study ($2^4 = 16$ cấu hình)

**Thiết lập**: `IRRA + RSTPReid` (`Base R@1 = 60.300%`, `Base mAP = 47.180%`), `bs=256`, `20 ep`, `lr=4e-5`, `K=10`, `α=0.2`.

### 4.1. Bảng kết quả đầy đủ trên GPU (`01-output-gpu`, đồng bộ với `00`, `02`, `03`)

| Run | Thành phần | Params | `ms/q` | Gal Best R@1 (ep) | ΔR@1 | Gal Best mAP (ep) | ΔmAP | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `abl_00_none` | `none` | 263,680 | 0.005 | 62.100 (2) | +1.800 | 48.010 (2) | +0.830 | 62.100 (`0.20`) | 48.042 (`0.40`) |
| `abl_01_a` | `a` (Noise) | 263,680 | 0.004 | 61.800 (2) | +1.500 | 47.912 (2) | +0.732 | 62.100 (`0.30`) | 48.059 (`0.50`) |
| `abl_02_b` | `b` (Type) | 264,704 | 0.005 | 62.000 (4) | +1.700 | 47.907 (1) | +0.727 | 62.450 (`0.30`) | 48.131 (`0.60`) |
| `abl_03_c` | `c` (Rank) | 269,312 | 0.004 | 62.150 (4) | +1.850 | 48.081 (7) | +0.901 | 62.150 (`0.20`) | 48.063 (`0.50`) |
| `abl_04_d` | `d` (Trans) | 2,367,488 | 0.020 | 61.650 (2) | +1.350 | 47.873 (4) | +0.693 | 62.100 (`0.60`) | 48.141 (`0.60`) |
| `abl_05_ab` | `a+b` | 264,704 | 0.005 | 61.950 (2) | +1.650 | 47.918 (1) | +0.738 | 62.050 (`0.30`) | 48.009 (`0.60`) |
| `abl_06_ac` | `a+c` | 269,312 | 0.004 | 62.450 (9) | +2.150 | 48.208 (20) | +1.028 | 62.450 (`0.20`) | 48.112 (`0.40`) |
| `abl_07_ad` | `a+d` | 2,367,488 | 0.020 | 61.400 (2) | +1.100 | 47.848 (6) | +0.668 | 62.050 (`0.50`) | 48.086 (`0.60`) |
| `abl_08_bc` | `b+c` | 270,336 | 0.005 | 62.650 (2) | +2.350 | 48.082 (18) | +0.902 | 62.750 (`0.00`) | 47.987 (`0.20`) |
| `abl_09_bd` | `b+d` | 2,368,512 | 0.021 | 61.500 (3) | +1.200 | 47.875 (4) | +0.695 | 61.950 (`0.30`) | 48.110 (`0.60`) |
| `abl_10_cd` | `c+d` | 2,373,120 | 0.020 | 62.400 (14) | +2.100 | 49.822 (17) | +2.642 | 62.400 (`0.20`) | **49.802 (`0.30`)** |
| `abl_11_abc` | `a+b+c` | 270,336 | 0.005 | 62.500 (4) | +2.200 | 48.134 (16) | +0.954 | 62.700 (`0.00`) | 48.107 (`0.10`) |
| `abl_12_abd` | `a+b+d` | 2,368,512 | 0.021 | 61.550 (3) | +1.250 | 47.861 (4) | +0.681 | 61.850 (`0.50`) | 48.133 (`0.50`) |
| `abl_13_acd` | `a+c+d` | 2,373,120 | 0.020 | 62.350 (5) | +2.050 | **49.925 (19)** | **+2.745** | 62.550 (`0.40`) | 48.329 (`0.40`) |
| `abl_14_bcd` | `b+c+d` | 2,374,144 | 0.021 | 62.500 (2) | +2.200 | 49.805 (17) | +2.625 | **63.000 (`0.30`)** | 48.056 (`0.40`) |
| **`abl_15_abcd`** | **`a+b+c+d`** | **2,374,144** | **0.021** | **62.800 (4)** | **+2.500** | **49.707 (16)** | **+2.527** | 62.800 (`0.00`) | 48.247 (`0.20`) |

### 4.2. Phân tích Ablation & đối chiếu `01-output-cpu`

- **Vai trò từng thành phần**:
  - `c (Rank Embedding)` là thành phần đơn mạnh nhất (`+1.850% R@1`).
  - Dùng Transformer `d` mà **thiếu `c`** (`d, ad, bd, abd`) giảm chất lượng (`61.40–61.65%`) vì attention mất thông tin thứ hạng ban đầu.
  - Ngược lại, **cặp `c + d` (Rank + Transformer)** tạo cú nhảy vọt ở `mAP`: toàn bộ 12 cấu hình thiếu `c+d` dừng quanh `47.85–48.21%`, trong khi 4 cấu hình có `c+d` đều bật lên **`49.71–49.93%` (`+2.53% → +2.75%`)**.
  - Kết hợp đủ **`a+b+c+d`** đạt đỉnh `Gal Best R@1 = 62.800%` (khớp tuyệt đối với Phần 0 và Phần 2).
- **Đối chiếu GPU (`01-output-gpu`) vs CPU (`01-output-cpu`)**:
  - Do PyTorch dùng hai bộ PRNG khác nhau trên CUDA (Philox) và CPU (Mersenne Twister), với cùng `seed=1`, 16 cấu hình phân bố cân bằng: **GPU thắng 7/16** (tối đa `+0.60%` ở `abl_00_none`), **hòa 1/16** (`abl_05_ab`), **CPU thắng 8/16** (trung bình GPU chỉ lệch `-0.09%` R@1). Trên CPU, `abl_15_abcd` đạt `63.150%` (ep 8) và `63.450%` (`α=0.10`), `abl_14_bcd` đạt `63.150%` / `63.250%`.
  - **Khuyến nghị cho báo cáo chính**: sử dụng bảng **GPU** để đảm bảo tính nhất quán tuyệt đối 100% (`62.800 / 49.707`) giữa Phần 0, 1, 2 và 3.

---

## 5. Phần 2 (`02-output`): Phân tích độ nhạy Top-K (`K = 5 → all`)

**Thiết lập**: `IRRA + RSTPReid` (`Base R@1=60.300, R@5=81.450, R@10=88.200, mAP=47.180, mINP=25.292`), `a+b+c+d`, `lr=4e-5`, `α=0.2`.

| Run | `train_K` | `eval_K` | Params | `ms/q` | Gal R@1 | ΔR@1 | Gal R@5 (@R1) | Gal R@10 | Gal mAP | ΔmAP | Gal mINP (@mAP) | Sweep Best R@1 (`α`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `topk_05` | 5 | 5 | 2,371,584 | 0.013 | 62.400 | +2.100 | 81.450 | 88.200 | 48.143 | +0.963 | 25.292 | 62.400 (`0.20`) |
| **`topk_10`** | **10** | **10** | **2,374,144** | **0.020** | **62.800** | **+2.500** | **82.350** | 88.200 | 49.707 | +2.527 | 26.953 | **62.800 (`0.00`)** |
| `topk_20` | 20 | 20 | 2,379,264 | 0.038 | 62.050 | +1.750 | 82.450 | 89.050 | 51.506 | +4.326 | 30.115 | 62.200 (`0.00`) |
| **`topk_50`** | **50** | **50** | **2,394,624** | **0.094** | 61.850 | +1.550 | **83.100** | **89.150** | **51.637** | **+4.457** | 30.874 | 61.850 (`0.20`) |
| `topk_100` | 100 | 100 | 2,420,224 | 0.192 | 62.050 | +1.750 | 82.700 | 88.750 | 51.400 | +4.220 | **31.769** | 62.300 (`0.30`) |
| `topk_256` | 256 | 256 | 2,500,096 | 0.521 | 60.800 | +0.500 | 82.500 | 88.250 | 48.905 | +1.725 | 27.663 | 60.850 (`0.40`) |
| `topk_100_eval_all` | 100 | 1000 | 2,420,224 | 2.578 | 62.200 | +1.900 | 83.250 | 88.800 | 51.175 | +3.995 | 31.437 | 62.300 (`0.30`) |

**Nhận xét**:
- **`K = 10`** là điểm ngọt (sweet spot) cho **R@1 (`62.800%`)** và tốc độ inference (**`0.020 ms/query`**), vì phần lớn ảnh đúng (true positives) và nhiễu khó (hard negatives) đã nằm gọn trong top-10.
- **`K = 20` và `K = 50`** khai phóng được trần `R@10` (`88.20 → 89.15%`), kéo nhiều ảnh positive bị rớt ở hạng 11–50 lên top đầu, giúp **`mAP` vọt tới `51.637% (+4.457%)`** và **`mINP` từ `25.292% → 31.769%` (ở `K=100`)**.
- **`K = 256`** suy giảm mạnh (`R@1` chỉ `+0.500%`, `mAP +1.725%`) do đưa quá nhiều mẫu âm dễ vào attention $O(K^2)$ và loss listwise CE.
- **`eval_all (K=1000)`** tăng độ trễ gấp **129×** so với `K=10` (`2.578` vs `0.020 ms/q`) mà vẫn kém `K=10` về R@1 và kém `K=50` về mAP → khẳng định chiến lược rerank cục bộ top-K nhỏ là tối ưu cả hiệu năng lẫn chi phí.

---

## 6. Phần 3 (`03-output`): Bảng kết quả chính — 5 Baseline × 3 Dataset (15 Run)

Tất cả 15 run đều chạy với đúng **`2,374,144` (~2.37M)** tham số train (`K=10`, `lr=4e-5`, `global_only`, `a+b+c+d`). Độ trễ rerank: `RSTPReid ~0.020–0.021 ms/q`, `CUHK-PEDES ~0.023 ms/q`, `ICFG-PEDES ~0.094 ms/q`.

### 6.1. Bảng tổng hợp 15 Run (nhóm theo Dataset)

| Dataset | Baseline | Base R@1 | Base mAP | Base mINP | Gal R@1 (`α=0.2`) | ΔR@1 | Gal mAP (`α=0.2`) | ΔmAP | Gal mINP (@mAP) | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **CUHK-PEDES** | `clip` | 68.616 | 61.412 | 45.199 | **69.298** | **+0.682** | **65.375** | **+3.963** | 51.509 (`+6.310`) | 69.298 (`0.20`) | 65.422 (`0.00`) |
| | `dm-adapter` | 72.450 | 64.716 | 48.197 | **72.840** | **+0.390** | **68.683** | **+3.967** | 54.718 (`+6.521`) | 72.840 (`0.20`) | 65.371 (`0.00`) |
| | `irra` | 73.164 | 66.102 | 50.272 | **73.424** | **+0.260** | **69.728** | **+3.626** | 56.540 (`+6.268`) | 73.473 (`0.00`) | 66.563 (`0.00`) |
| | `rde` | 75.650 | 67.758 | 51.800 | **75.861** | **+0.211** | **71.355** | **+3.597** | 57.909 (`+6.109`) | 75.877 (`0.40`) | 70.274 (`0.00`) |
| | `itself` | 76.543 | 69.278 | 53.996 | **76.608** | **+0.065** | **72.963** | **+3.685** | 60.463 (`+6.467`) | **76.738 (`0.50`)** | **72.976 (`0.00`)** |
| **ICFG-PEDES** | `clip` | 56.832 | 31.737 | 5.035 | **58.051** | **+1.219** | **32.725** | **+0.988** | 5.035 (`+0.000`) | 58.142 (`0.00`) | 32.092 (`0.00`) |
| | `dm-adapter` | 62.576 | 36.577 | 6.941 | **63.377** | **+0.801** | **37.586** | **+1.009** | 6.941 (`+0.000`) | 63.467 (`0.00`) | 36.946 (`0.00`) |
| | `irra` | 63.442 | 38.045 | 7.912 | **64.082** | **+0.640** | **38.947** | **+0.902** | 7.912 (`+0.000`) | 64.127 (`0.00`) | 38.305 (`0.00`) |
| | `rde` | 67.216 | 40.185 | 7.958 | **67.422** | **+0.206** | **41.048** | **+0.863** | 7.958 (`+0.000`) | 67.422 (`0.20`) | 40.398 (`0.20`) |
| | `itself` | 68.954 | 43.557 | 9.934 | 68.934 | -0.020 | **44.293** | **+0.736** | 9.934 (`+0.000`) | **69.004 (`0.50`)** | 43.785 (`0.20`) |
| **RSTPReid** | `clip` | 54.950 | 43.964 | 22.655 | **57.000** | **+2.050** | **46.083** | **+2.119** | 23.851 (`+1.196`) | 57.000 (`0.20`) | 45.849 (`0.30`) |
| | `dm-adapter` | 60.150 | 47.094 | 25.735 | 60.000 | -0.150 | **50.217** | **+3.123** | 28.129 (`+2.394`) | **60.650 (`0.80`)** | 47.723 (`0.50`) |
| | `irra` | 60.300 | 47.180 | 25.292 | **62.800** | **+2.500** | **49.707** | **+2.527** | 26.953 (`+1.661`) | 62.800 (`0.00`) | 48.247 (`0.20`) |
| | `rde` | 65.200 | 50.887 | 27.950 | 64.800 | -0.400 | **53.197** | **+2.310** | 30.079 (`+2.129`) | 65.200 (`1.00`) | 53.129 (`0.20`) |
| | `itself` | 66.850 | 52.885 | 30.060 | 66.250 | -0.600 | **54.691** | **+1.806** | 32.103 (`+2.043`) | **66.900 (`0.90`)** | 54.298 (`0.40`) |

### 6.2. Thống kê tổng hợp theo Dataset & Baseline

| Nhóm | Số run | Mean ΔR@1 (`α=0.2`) | Mean ΔR@1 (Sweep) | Mean ΔmAP (`α=0.2`) | Số run thắng `mAP` | Số run thắng `R@1` (Sweep) |
|---|---:|---:|---:|---:|---:|---:|
| **CUHK-PEDES** | 5 | +0.322% | +0.361% | **+3.768%** | 5/5 | 5/5 |
| **ICFG-PEDES** | 5 | +0.569% | +0.628% | +0.900% | 5/5 | 5/5 |
| **RSTPReid** | 5 | +0.680% | **+1.020%** | +2.377% | 5/5 | 4/5 (1 hòa) |
| `clip` | 3 | **+1.317%** | **+1.347%** | +2.357% | 3/3 | 3/3 |
| `irra` | 3 | +1.133% | +1.165% | +2.352% | 3/3 | 3/3 |
| `dm-adapter` | 3 | +0.347% | +0.594% | **+2.700%** | 3/3 | 3/3 |
| `rde` | 3 | +0.006% | +0.144% | +2.257% | 3/3 | 2/3 (1 hòa) |
| `itself` | 3 | -0.185% | +0.098% | +2.076% | 3/3 | 3/3 |
| **Toàn bộ** | **15** | **+0.524%** | **+0.670%** | **+2.348%** | **15/15** | **14/15 (1 hòa)** |

**Phân tích chuyên sâu**:
1. **Cải thiện `mAP` & `mINP` cực kỳ đồng đều và ấn tượng**: Cả `15/15` trường hợp đều tăng `mAP`, kể cả trên SOTA mạnh nhất (`ITSELF`: `+3.685%` trên CUHK, `+1.806%` trên RSTP). Trên CUHK-PEDES (nhiều ảnh gallery per ID hơn), `mINP` tăng mạnh `+6.11% → +6.52%`, chứng tỏ Transformer đã kéo nhóm ảnh đúng khó nhất lên sát đầu danh sách. *(Riêng `ICFG-PEDES` có 10 ảnh/người nhưng rất nhiều query tương ứng nhiều ảnh phân tán ngoài top-10 nên `mINP` giữ nguyên tại `K=10`.)*
2. **Quy luật dịch chuyển của $\alpha$ tối ưu**: Với `CLIP` và `IRRA`, $\alpha$ tối ưu thường nằm ở `0.0–0.2` (tin nhiều vào reranker). Với các baseline dual-branch mạnh (`RDE`, `ITSELF`), $\alpha$ tối ưu tự động dịch lên `0.4–0.9` — khẳng định tầm quan trọng của `alpha_sweep` như một cơ chế hiệu chỉnh nhẹ không cần train lại.
3. **Độ chênh epoch đỉnh `R@1` vs `mAP`**: `best.pth` hiện lưu theo `Gal R@1` ở epoch sớm (`ep 3–7`), nên bảng Sweep trên `best.pth` đôi khi cho `Sweep Best mAP` thấp hơn cột `Gal Best mAP` (vốn đạt đỉnh ở `ep 16–20`).

---

## 7. Phần 4 (`04-output`): Cross-Dataset Generalization (`4A`, `4B`, `4C`)

### 7.1. Kịch bản `4A` — True Zero-Shot Cross-Domain (Backbone A + Reranker A → Test B, `IRRA`, 6 cặp)

| Cặp chuyển (`A → B`) | Base R@1 | Base R@5 | Base mAP | Base mINP | Gal R@1 (`α=0.2`) | ΔR@1 | Gal R@5 | Gal mAP (`α=0.2`) | ΔmAP | Gal mINP | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `CUHK → ICFG` | 42.367 | 62.132 | 21.767 | 1.948 | **42.669** | **+0.302** | 61.931 | **21.830** | **+0.063** | 1.948 | 42.705 (`0.00`) | 21.832 (`0.00`) |
| `CUHK → RSTP` | 53.300 | 77.050 | 39.618 | 16.589 | **53.750** | **+0.450** | 76.950 | **39.997** | **+0.379** | 16.947 | 53.800 (`0.10`) | 40.025 (`0.10`) |
| `ICFG → CUHK` | 33.398 | 56.287 | 31.551 | 19.215 | **36.160** | **+2.762** | **58.837** | **32.989** | **+1.438** | 19.892 | **36.387 (`0.00`)** | **33.131 (`0.00`)** |
| `ICFG → RSTP` | 45.300 | 69.250 | 36.825 | 18.394 | 45.150 | -0.150 | **69.600** | **37.729** | **+0.904** | 18.758 | **45.350 (`0.80`)** | 37.740 (`0.00`) |
| `RSTP → CUHK` | 32.814 | 55.214 | 30.284 | 17.601 | **33.691** | **+0.877** | **55.864** | **30.997** | **+0.713** | 18.068 | 33.951 (`0.60`) | 30.997 (`0.20`) |
| `RSTP → ICFG` | 32.316 | 49.673 | 20.543 | 3.837 | **35.097** | **+2.781** | **51.310** | **20.938** | **+0.395** | 3.837 | 35.097 (`0.20`) | 20.946 (`0.00`) |

- **6/6 hướng đều tăng `mAP`**, **5/6 tăng `R@1` ngay ở `α=0.2`** (**6/6 sau sweep**). Khi độ lệch miền lớn (`RSTP→ICFG`, `ICFG→CUHK`), `GalleryContext` tự chỉnh lại bảng xếp hạng top-10 và cứu gần **`+2.8% R@1`** hoàn toàn không cần nhìn thấy dữ liệu miền B.

---

### 7.2. Kịch bản `4B` — Reranker Transfer Only (Backbone B + Reranker A → Test B, 30 run)

#### Tóm tắt thống kê `4B` (30 cặp)

| Nhóm | Số cặp | ΔR@1 (`α=0.2`) | ΔmAP (`α=0.2`) | Thắng `mAP` (`α=0.2`) | Thắng `R@1` (Sweep) | Thắng `mAP` (Sweep) | Mean ΔmAP (Sweep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nguồn `CUHK-PEDES` | 10 | -0.291% | **+0.776%** | 9/10 | — | 10/10 | **+0.807%** |
| Nguồn `ICFG-PEDES` | 10 | -0.273% | +0.114% | 7/10 | — | 10/10 | +0.244% |
| Nguồn `RSTPReid` | 10 | -1.032% | -0.056% | 5/10 | — | 10/10 | +0.235% |
| **Tổng 30 cặp** | **30** | **-0.532%** | **+0.278%** | **21/30** | **17/30 thắng, 13/30 hòa** | **30/30** | **+0.429%** |

<details>
<summary><b>Bảng chi tiết đầy đủ 30 cặp 4B (nhấn để mở rộng)</b></summary>

| Baseline | Hướng (`A → B`) | Base R@1 | Base mAP | Gal R@1 (`α=0.2`) | ΔR@1 | Gal mAP (`α=0.2`) | ΔmAP | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `clip` | `RSTP → CUHK` | 68.616 | 61.412 | 66.472 | -2.144 | 60.258 | -1.154 | 68.681 (`0.70`) | 61.491 (`0.90`) |
| `clip` | `ICFG → CUHK` | 68.616 | 61.412 | 68.470 | -0.146 | 61.240 | -0.172 | 68.632 (`0.90`) | 61.463 (`0.70`) |
| `clip` | `RSTP → ICFG` | 56.832 | 31.737 | 56.046 | -0.786 | 31.826 | +0.089 | 57.124 (`0.70`) | 31.878 (`0.60`) |
| `clip` | `CUHK → ICFG` | 56.832 | 31.737 | 56.565 | -0.267 | 32.419 | +0.682 | 56.832 (`1.00`) | 32.440 (`0.00`) |
| `clip` | `CUHK → RSTP` | 54.950 | 43.964 | 54.400 | -0.550 | 45.704 | +1.740 | 55.450 (`0.80`) | 45.794 (`0.00`) |
| `clip` | `ICFG → RSTP` | 54.950 | 43.964 | **55.350** | **+0.400** | 44.157 | +0.193 | 55.550 (`0.10`) | 44.211 (`0.40`) |
| `dm_adapter` | `RSTP → CUHK` | 72.450 | 64.716 | 71.296 | -1.154 | 64.156 | -0.560 | 72.450 (`1.00`) | 64.718 (`0.90`) |
| `dm_adapter` | `ICFG → CUHK` | 72.450 | 64.716 | 72.190 | -0.260 | 64.694 | -0.022 | 72.450 (`1.00`) | 64.866 (`0.50`) |
| `dm_adapter` | `RSTP → ICFG` | 62.576 | 36.577 | 62.480 | -0.096 | 36.668 | +0.091 | 62.681 (`0.50`) | 36.673 (`0.50`) |
| `dm_adapter` | `CUHK → ICFG` | 62.576 | 36.577 | **62.868** | **+0.292** | 36.721 | +0.144 | 62.868 (`0.20`) | 36.725 (`0.00`) |
| `dm_adapter` | `CUHK → RSTP` | 60.150 | 47.094 | 59.550 | -0.600 | 47.439 | +0.345 | 60.250 (`0.90`) | 47.445 (`0.10`) |
| `dm_adapter` | `ICFG → RSTP` | 60.150 | 47.094 | 60.050 | -0.100 | 47.514 | +0.420 | 60.300 (`0.60`) | 47.528 (`0.40`) |
| `irra` | `RSTP → CUHK` | 73.164 | 66.102 | 71.995 | -1.169 | 65.607 | -0.495 | 73.229 (`0.90`) | 66.124 (`0.90`) |
| `irra` | `ICFG → CUHK` | 73.164 | 66.102 | 72.758 | -0.406 | 66.015 | -0.087 | 73.213 (`0.90`) | 66.160 (`0.70`) |
| `irra` | `RSTP → ICFG` | 63.442 | 38.045 | 62.923 | -0.519 | 38.074 | +0.029 | 63.457 (`0.90`) | 38.100 (`0.70`) |
| `irra` | `CUHK → ICFG` | 63.442 | 38.045 | **63.518** | **+0.076** | 38.130 | +0.085 | 63.598 (`0.50`) | 38.132 (`0.10`) |
| `irra` | `CUHK → RSTP` | 60.300 | 47.180 | 60.000 | -0.300 | 47.286 | +0.106 | 60.300 (`1.00`) | 47.297 (`0.10`) |
| `irra` | `ICFG → RSTP` | 60.300 | 47.180 | 59.950 | -0.350 | 47.078 | -0.102 | 60.300 (`1.00`) | 47.283 (`0.70`) |
| `rde` | `RSTP → CUHK` | 75.650 | 67.758 | 74.529 | -1.121 | 68.836 | +1.078 | 75.650 (`1.00`) | 68.898 (`0.40`) |
| `rde` | `ICFG → CUHK` | 75.650 | 67.758 | 75.179 | -0.471 | 67.516 | -0.242 | 75.747 (`0.90`) | 67.809 (`0.90`) |
| `rde` | `RSTP → ICFG` | 67.216 | 40.185 | 66.722 | -0.494 | 40.603 | +0.418 | 67.216 (`0.90`) | 40.606 (`0.10`) |
| `rde` | `CUHK → ICFG` | 67.216 | 40.185 | 66.954 | -0.262 | 40.458 | +0.273 | 67.216 (`1.00`) | 40.465 (`0.00`) |
| `rde` | `CUHK → RSTP` | 65.200 | 50.887 | 65.150 | -0.050 | 52.157 | +1.270 | 65.500 (`0.50`) | 52.261 (`0.00`) |
| `rde` | `ICFG → RSTP` | 65.200 | 50.887 | 64.250 | -0.950 | 51.042 | +0.155 | 65.450 (`0.70`) | 51.200 (`0.60`) |
| `itself` | `RSTP → CUHK` | 76.543 | 69.278 | 74.951 | -1.592 | 69.142 | -0.136 | 76.543 (`1.00`) | 69.564 (`0.70`) |
| `itself` | `ICFG → CUHK` | 76.543 | 69.278 | 76.397 | -0.146 | 69.647 | +0.369 | 76.576 (`0.90`) | 69.689 (`0.40`) |
| `itself` | `RSTP → ICFG` | 68.954 | 43.557 | 67.710 | -1.244 | 43.641 | +0.084 | 68.954 (`1.00`) | 43.667 (`0.50`) |
| `itself` | `CUHK → ICFG` | 68.954 | 43.557 | 68.400 | -0.554 | 44.108 | +0.551 | 68.954 (`1.00`) | 44.121 (`0.00`) |
| `itself` | `CUHK → RSTP` | 66.850 | 52.885 | 66.150 | -0.700 | **55.444** | **+2.559** | 66.850 (`1.00`) | **55.501 (`0.00`)** |
| `itself` | `ICFG → RSTP` | 66.850 | 52.885 | 66.550 | -0.300 | 53.509 | +0.624 | 66.850 (`1.00`) | 53.509 (`0.20`) |

</details>

**Ý nghĩa khoa học khi đặt cạnh `4A`**:
- `4A` ghép **cùng không gian đặc trưng** (`Backbone A + Reranker A`) đạt tối đa `+2.78% R@1`; còn `4B` ghép **lệch không gian** (`Backbone B + Reranker A`) bị rớt R@1 ở `α=0.2`, dù `CUHK` (tập đa dạng) chuyển sang `RSTP` vẫn kéo `mAP` lên tới **`+2.559%`** (`ITSELF`) và **`+1.740%`** (`CLIP`). Điều này chứng minh `GalleryContext` thực sự phụ thuộc vào **hình học không gian đặc trưng (feature-space geometry)** của backbone đi kèm.

---

### 7.3. Kịch bản `4C` — Lightweight Supervised Domain Adaptation (Đóng băng Backbone A + Train nhẹ `2.37M` trên Train B)

| Kịch bản (`IRRA → Test RSTPReid`) | Tham số train | R@1 (`α=0.2`) | ΔR@1 vs Zero-Shot | R@5 | mAP (`α=0.2`) | ΔmAP | mINP | Sweep Best R@1 (`α`) | Sweep Best mAP (`α`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Zero-shot `IRRA(CUHK)` (Base) | `0` | 53.300 | — | 77.050 | 39.618 | — | 16.589 | — | — |
| `4A`: Zero-shot + Reranker(`CUHK`) | `0` | 53.750 | +0.450 | 76.950 | 39.997 | +0.379 | 16.947 | 53.800 (`0.10`) | 40.025 (`0.10`) |
| **`4C`: Đóng băng `IRRA(CUHK)` + Adapt `GalleryContext`** | **`2.37M`** | **58.750** | **+5.450** | **79.550** | **41.583** | **+1.965** | **17.152** | **58.900 (`0.40`)** | **41.792 (`0.60`)** |
| Zero-shot `IRRA(ICFG)` (Base) | `0` | 45.300 | — | 69.250 | 36.825 | — | 18.394 | — | — |
| `4A`: Zero-shot + Reranker(`ICFG`) | `0` | 45.150 | -0.150 | 69.600 | 37.729 | +0.904 | 18.758 | 45.350 (`0.80`) | 37.740 (`0.00`) |
| **`4C`: Đóng băng `IRRA(ICFG)` + Adapt `GalleryContext`** | **`2.37M`** | **59.300** | **+14.000** | **76.000** | **42.075** | **+5.250** | **19.378** | **59.300 (`0.20`)** | **42.075 (`0.20`)** |
| *(Tham chiếu)* Full fine-tune `IRRA` trực tiếp trên `RSTP` | `~150M` | `60.300` | — | `81.450` | `47.180` | — | `25.292` | — | — |

- Chỉ cập nhật **`2.37M` tham số (~1.5% quy mô `IRRA`)** trên tập embedding đóng băng (hoàn toàn không chạm ảnh gốc hay backbone), `4C` đẩy **`ICFG→RSTP`** từ `45.300% → 59.300%` (**`+14.000% R@1`**, **`+6.750% R@5`**, **`+5.250% mAP`**), chỉ còn kém bản full fine-tune `150M` đúng **`1.00% R@1`**.
- **Lưu ý thuật ngữ khi viết KLTN**: gọi chính xác kịch bản `4C` là **Lightweight Supervised Domain Adaptation** (hoặc *Parameter-Efficient Post-Hoc Adaptation* trên embeddings đóng băng — có dùng `RSTPReid train split` tách biệt hoàn toàn khỏi `test`), tránh dùng nhầm nhãn Test-Time Adaptation (TTA).

---

## 8. Tổng kết hạn chế & Hướng mở rộng cho Khóa luận

1. **Tiêu chí chọn checkpoint `best.pth`**: Hiện tại `train_embeddings.py` chỉ lưu `best.pth` theo `Gal R@1` ở `α=0.2` cố định. Đề xuất mở rộng lưu thêm `best_map.pth` hoặc chọn theo điểm cân bằng `(R@1 + mAP)/2`, đồng thời chạy thêm đa seed (ví dụ 5 seed trên GPU) cho bảng chính trên tập nhỏ như `RSTPReid` để báo cáo `mean ± std`.
2. **Đánh đổi `K=10` vs `K=20/50`**: `K=10` khóa cứng trần `R@10`. Trong các bài toán tìm kiếm ưu tiên độ phủ (`mAP`/`mINP`/`R@10`) thay vì chỉ top-1, nên chọn `K=20` hoặc `K=50` (chỉ `0.038–0.094 ms/q`).
3. **Căn chỉnh không gian cho `4B`**: Để tái sử dụng một checkpoint reranker duy nhất qua nhiều backbone khác nhau mà không suy giảm `R@1`, hướng mở rộng tự nhiên là thêm một lớp linear adapter nhẹ hoặc huấn luyện đa-backbone trên đầu vào của `GalleryContext`.
