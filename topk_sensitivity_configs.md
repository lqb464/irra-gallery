# Phân tích Độ nhạy Top-K (`K = 5, 10, 20, 50, 100, 256, all`)

## 1. Thuật ngữ học thuật: Cái này là Ablation hay Hyperparameter Tuning?

- **Tên gọi chuẩn**: **Hyperparameter Sensitivity Analysis (Phân tích độ nhạy siêu tham số)** đối với kích thước danh sách ứng viên $K$.
- **Khác biệt để phân biệt khi viết KLTN**:
  - **Component Ablation Study** ([ablation_configs.md](file:///home/lqb464/Desktop/irra/ablation_configs.md)): bật/tắt các **thành phần kiến trúc** `(a), (b), (c), (d)` để chứng minh khối nào đóng góp gì.
  - **Hyperparameter Sensitivity Analysis** (file này): giữ nguyên kiến trúc tối ưu, thay đổi **giá trị siêu tham số $K$** để phân tích đánh đổi giữa **độ chính xác (R@1, R@10, mAP)**, **tốc độ suy luận (`rerank_ms/q`)**, và **bộ nhớ $O(K^2)$**.
  - *(Trong báo cáo KLTN/paper, hai phần này thường đứng cạnh nhau trong cùng mục "Ablation Study & Hyperparameter Analysis".)*

---

## 2. Phân tích VRAM $O((K+1)^2)$ & xử lý mốc `K = all` trên Kaggle T4 (16 GB)

Transformer Self-Attention 8-head có độ phức tạp bộ nhớ $O(B \cdot H \cdot (K+1)^2)$:

| Mốc `K` | Số token / câu | Train (`bs=256`) | Eval (`RSTPReid` $N_{test}=1,000$) | Cách chạy trên Kaggle T4 16GB |
|---|---:|---|---|---|
| `5, 10, 20, 50` | `6..51` | Nhẹ (< 0.2 GB) | Rất nhanh | Chạy thẳng `--grad_accum_steps 1` |
| `100` | `101` | ~0.5 GB | Nhanh | Chạy thẳng `--grad_accum_steps 1` |
| `256` *(mốc phụ)* | `257` | ~2.7 GB *(nếu `bs=256`)* | Chậm hơn | Dùng `--grad_accum_steps 4` (micro-batch 64, effective `bs=256` giữ nguyên) |
| **`all` lúc Train** | `18,505`–`34,674` | **~11–38 GB cho riêng 1 query** | — | **Bất khả thi về VRAM khi train trên 16GB GPU** (chứng minh thực nghiệm vì sao bắt buộc phải lọc Top-K) |
| **`all` lúc Eval** | `1,000` (`RSTP`) / `3,074` (`CUHK`) | Train với `K=100` | Tự chia chunk nhỏ (`eff_chunk=15` trên RSTP) | Chạy được qua `--candidate_topk 100 --eval_candidate_topk all` *(tính năng mới đã tích hợp)* |

---

## Phần 1: Setup trên Kaggle

```python
!git clone --depth 1 -b main https://github.com/lqb464/irra-gallery.git /kaggle/working/irra-gallery
%cd /kaggle/working/irra-gallery
!pip install -q ftfy regex prettytable easydict yacs pyyaml
```

*(Đảm bảo đã có sẵn file `.pt`, ví dụ `irra_rstpreid.pt`, từ [multi_baseline_configs.md](file:///home/lqb464/Desktop/irra/multi_baseline_configs.md).)*

---

## Phần 2: Cách 1 — Script tự động chạy toàn bộ dải Top-K (`bs=256, 20 epoch`)

Cập nhật `EMB_FILE` và `BEST_LR` (mức thắng từ Pha 1 sweep `bs=256, 20 epoch`) trước khi chạy:

```bash
%%bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-topk-sensitivity"
BEST_LR="4e-5"
BEST_ALPHA="0.2"

# Format: "RUN_NAME|TRAIN_K|EVAL_K|GRAD_ACCUM"
RUNS=(
  "topk_05|5|5|1"
  "topk_10|10|10|1"
  "topk_20|20|20|1"
  "topk_50|50|50|1"
  "topk_100|100|100|1"
  "topk_256|256|256|4"
  "topk_100_eval_all|100|all|1"
)

for ENTRY in "${RUNS[@]}"; do
  IFS="|" read -r NAME TK EK ACCUM <<< "$ENTRY"
  echo "================ Running $NAME (train_K=$TK, eval_K=$EK, accum=$ACCUM) ================"
  python train_embeddings.py \
    --name "$NAME" \
    --embeddings_file "$EMB_FILE" \
    --output_dir "$OUT_DIR" \
    --batch_size 256 --grad_accum_steps "$ACCUM" \
    --num_epoch 20 --warmup_epochs 2 \
    --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 \
    --candidate_topk "$TK" --eval_candidate_topk "$EK" --memory_layers 1 \
    --rerank_alpha "$BEST_ALPHA" --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
done
```

---

## Phần 3: Cách 2 — Các lệnh riêng lẻ copy-paste

Khai báo biến chung:
```bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-topk-sensitivity"
BEST_LR="4e-5"
```

### `K = 5`
```bash
!python train_embeddings.py --name topk_05 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 5 --eval_candidate_topk 5 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K = 10`
```bash
!python train_embeddings.py --name topk_10 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --eval_candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K = 20`
```bash
!python train_embeddings.py --name topk_20 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 20 --eval_candidate_topk 20 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K = 50`
```bash
!python train_embeddings.py --name topk_50 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 50 --eval_candidate_topk 50 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K = 100`
```bash
!python train_embeddings.py --name topk_100 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 100 --eval_candidate_topk 100 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K = 256` *(dùng `--grad_accum_steps 4` để giữ nguyên effective `batch_size=256`)*
```bash
!python train_embeddings.py --name topk_256 --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 4 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 256 --eval_candidate_topk 256 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### `K_train = 100`, `K_eval = all` *(rerank toàn bộ gallery test)*
```bash
!python train_embeddings.py --name topk_100_eval_all --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 1 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 100 --eval_candidate_topk all --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### *(Tùy chọn)* Mốc `K_train = all` (chỉ chạy được khi tắt Transformer `--disable_transformer` hoặc trên GPU VRAM cực lớn)
```bash
!python train_embeddings.py --name topk_all_notrans --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --grad_accum_steps 16 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk all --eval_candidate_topk all --disable_transformer --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

---

## Phần 4: Cell Python tự động tổng hợp bảng Markdown (kèm tốc độ `rerank_ms/q`)

```python
import glob, os, re

out_dir = "/kaggle/working/es-topk-sensitivity"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Run | train_K | eval_K | Base R@1 | Base R@10 | Base mAP | Gal Best R@1 | Gal R@5 | Gal R@10 | Gal Best mAP | ΔR@1 | ΔmAP | ms/query |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

for log_path in logs:
    run_name = os.path.basename(os.path.dirname(log_path)).split("_topk_")[-1]
    txt = open(log_path).read()

    tk_m = re.search(r"train_K=(\d+)", txt)
    ek_m = re.search(r"eval_K=(\d+)", txt)
    tk = tk_m.group(1) if tk_m else "?"
    ek = ek_m.group(1) if ek_m else "?"

    base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", txt)
    b_r1, b_r10, b_map = (float(base_m.group(1)), float(base_m.group(2)), float(base_m.group(3))) if base_m else (0.0, 0.0, 0.0)

    gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", txt)
    best_r1_row = max(gal_rows, key=lambda r: float(r[0])) if gal_rows else ("0", "0", "0", "0")
    best_map = max((float(r[3]) for r in gal_rows), default=0.0)

    ms_vals = [float(x) for x in re.findall(r"rerank_ms/q=([\d.]+)", txt)]
    avg_ms = sum(ms_vals) / len(ms_vals) if ms_vals else 0.0

    g_r1, g_r5, g_r10 = float(best_r1_row[0]), float(best_r1_row[1]), float(best_r1_row[2])
    print(
        f"| `topk_{run_name}` | {tk} | {ek} | {b_r1:.3f} | {b_r10:.3f} | {b_map:.3f} | "
        f"{g_r1:.3f} | {g_r5:.3f} | {g_r10:.3f} | {best_map:.3f} | "
        f"{g_r1 - b_r1:+.3f} | {best_map - b_map:+.3f} | {avg_ms:.3f} |"
    )
```
