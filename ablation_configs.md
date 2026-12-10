# Ablation Study 16 Cấu hình ($2^4$) cho `enhanced-simple`

Tài liệu này hướng dẫn chạy đầy đủ **16 cấu hình** ($2^4$ tổ hợp Bật/Tắt) để đánh giá đóng góp độc lập và tương tác của 4 thành phần cốt lõi trong `GalleryContext`:

| Ký hiệu | Thành phần | Khi BẬT (ON) | Khi TẮT (OFF) | Tham số (`512-d, K=10`) |
|---|---|---|---|---:|
| **(a)** | **Feature Noise + L2-Renorm** | `--rerank_feat_noise 0.01` | `--rerank_feat_noise 0.0` | `0` |
| **(b)** | **Modality Type Embedding** | *(mặc định BẬT)* | `--disable_type_embed` | `+1,024` |
| **(c)** | **Rank Embedding (+ Rank Dropout 0.5)** | *(mặc định BẬT)* | `--disable_rank_embed` | `+5,632` |
| **(d)** | **Transformer Encoder Block (1L Pre-LN)** | `--memory_layers 1` | `--disable_transformer` | `+2,103,808` |

> **Lưu ý kiến trúc quan trọng để giải thích trong KLTN**:
> 1. **Về `(a)`**: Embedding xuất trong `.pt` đã được L2-normalize sẵn để tính `base_scores`. Ở bước vào reranker, code luôn thực hiện L2-norm cho đồng nhất thang đo train/eval; bật `(a)` tương ứng với việc **cộng thêm Gaussian noise (`0.01`) khi train rồi L2-renorm lại** để chống học thuộc vector tĩnh.
> 2. **Về `(d)` và cấu hình `A00 (none)`**: Khi tắt `(d)` (`--disable_transformer`), chuỗi vẫn đi qua khung cố định `input_norm (LayerNorm) → input_dropout → out_proj (Linear 512→512) → L2-norm → Cosine`. Do đó `A00 (none)` đóng vai trò **mốc chiếu tuyến tính độc lập** (không có Self-Attention tương tác giữa các ảnh Top-K, `263,680` tham số), còn khi bật `(d)` mới có **tương tác listwise** giữa query và $K$ ứng viên (`2,374,144` tham số khi bật đủ `a+b+c+d`).
> 3. **Các thành phần giữ cố định xuyên suốt 16 run để đảm bảo công bằng**: Top-K toàn gallery (`K=10`), `out_proj`, Listwise Cross-Entropy (`τ=0.07`, `label_smoothing=0.05`), `rerank_dropout=0.3`, `rerank_alpha=0.2`, Top-K boundary shift, `batch_size=256`, `num_epoch=20`, `AdamW`.

---

## Phần 1: Bảng tra cứu 16 cấu hình (`A00`–`A15`)

| Mã | Tổ hợp | (a) Noise | (b) Type | (c) Rank | (d) Trans | Cờ CLI khác biệt | Tham số (512-d) |
|---|---|:-:|:-:|:-:|:-:|---|---:|
| `A00` | `none` | OFF | OFF | OFF | OFF | `--rerank_feat_noise 0.0 --disable_type_embed --disable_rank_embed --disable_transformer` | `263,680` |
| `A01` | `a` | ON | OFF | OFF | OFF | `--rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed --disable_transformer` | `263,680` |
| `A02` | `b` | OFF | ON | OFF | OFF | `--rerank_feat_noise 0.0 --disable_rank_embed --disable_transformer` | `264,704` |
| `A03` | `c` | OFF | OFF | ON | OFF | `--rerank_feat_noise 0.0 --disable_type_embed --disable_transformer` | `269,312` |
| `A04` | `d` | OFF | OFF | OFF | ON | `--rerank_feat_noise 0.0 --disable_type_embed --disable_rank_embed` | `2,367,488` |
| `A05` | `a+b` | ON | ON | OFF | OFF | `--rerank_feat_noise 0.01 --disable_rank_embed --disable_transformer` | `264,704` |
| `A06` | `a+c` | ON | OFF | ON | OFF | `--rerank_feat_noise 0.01 --disable_type_embed --disable_transformer` | `269,312` |
| `A07` | `a+d` | ON | OFF | OFF | ON | `--rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed` | `2,367,488` |
| `A08` | `b+c` | OFF | ON | ON | OFF | `--rerank_feat_noise 0.0 --disable_transformer` | `270,336` |
| `A09` | `b+d` | OFF | ON | OFF | ON | `--rerank_feat_noise 0.0 --disable_rank_embed` | `2,368,512` |
| `A10` | `c+d` | OFF | OFF | ON | ON | `--rerank_feat_noise 0.0 --disable_type_embed` | `2,373,120` |
| `A11` | `a+b+c` | ON | ON | ON | OFF | `--rerank_feat_noise 0.01 --disable_transformer` | `270,336` |
| `A12` | `a+b+d` | ON | ON | OFF | ON | `--rerank_feat_noise 0.01 --disable_rank_embed` | `2,368,512` |
| `A13` | `a+c+d` | ON | OFF | ON | ON | `--rerank_feat_noise 0.01 --disable_type_embed` | `2,373,120` |
| `A14` | `b+c+d` | OFF | ON | ON | ON | `--rerank_feat_noise 0.0` | `2,374,144` |
| `A15` | `a+b+c+d` (Full) | ON | ON | ON | ON | `--rerank_feat_noise 0.01` | `2,374,144` |

---

## Phần 2: Setup trên Kaggle

```python
!git clone --depth 1 -b main https://github.com/lqb464/irra-gallery.git /kaggle/working/irra-gallery
%cd /kaggle/working/irra-gallery
!pip install -q ftfy regex prettytable easydict yacs pyyaml
```

*(Chuẩn bị sẵn file `.pt` bằng [multi_baseline_configs.md](file:///home/lqb464/Desktop/irra/multi_baseline_configs.md) hoặc gắn Kaggle Dataset chứa file `.pt` đã xuất.)*

---

## Phần 3: Cách 1 — Chạy tự động trọn bộ 16 cấu hình (~10–15 phút trên 1 GPU T4)

Cập nhật `EMB_FILE` (ví dụ `irra_rstpreid.pt`) và `BEST_LR` (lấy mức thắng từ Pha 1 sweep `bs=256, 20 epoch` ở [multi_baseline_configs.md](file:///home/lqb464/Desktop/irra/multi_baseline_configs.md)):

```bash
%%bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-ablation-16"
BEST_LR="4e-5"
BEST_K="10"
BEST_ALPHA="0.2"

CONFIGS=(
  "abl_00_none|0.0|--disable_type_embed --disable_rank_embed --disable_transformer"
  "abl_01_a|0.01|--disable_type_embed --disable_rank_embed --disable_transformer"
  "abl_02_b|0.0|--disable_rank_embed --disable_transformer"
  "abl_03_c|0.0|--disable_type_embed --disable_transformer"
  "abl_04_d|0.0|--disable_type_embed --disable_rank_embed"
  "abl_05_ab|0.01|--disable_rank_embed --disable_transformer"
  "abl_06_ac|0.01|--disable_type_embed --disable_transformer"
  "abl_07_ad|0.01|--disable_type_embed --disable_rank_embed"
  "abl_08_bc|0.0|--disable_transformer"
  "abl_09_bd|0.0|--disable_rank_embed"
  "abl_10_cd|0.0|--disable_type_embed"
  "abl_11_abc|0.01|--disable_transformer"
  "abl_12_abd|0.01|--disable_rank_embed"
  "abl_13_acd|0.01|--disable_type_embed"
  "abl_14_bcd|0.0|"
  "abl_15_abcd|0.01|"
)

for ENTRY in "${CONFIGS[@]}"; do
  IFS="|" read -r NAME NOISE FLAGS <<< "$ENTRY"
  echo "================ Running $NAME ================"
  python train_embeddings.py \
    --name "$NAME" \
    --embeddings_file "$EMB_FILE" \
    --output_dir "$OUT_DIR" \
    --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
    --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 \
    --candidate_topk "$BEST_K" --memory_layers 1 \
    --rerank_alpha "$BEST_ALPHA" --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_label_smoothing 0.05 \
    --rerank_feat_noise "$NOISE" $FLAGS
done
```

---

## Phần 4: Cách 2 — 16 lệnh riêng lẻ copy-paste

Khai báo biến chung trước khi chạy từng ô bên dưới:
```bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-ablation-16"
BEST_LR="4e-5"
```

### `A00` — `none` (0/0/0/0)
```bash
!python train_embeddings.py --name abl_00_none --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_type_embed --disable_rank_embed --disable_transformer
```

### `A01` — `a` (1/0/0/0)
```bash
!python train_embeddings.py --name abl_01_a --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed --disable_transformer
```

### `A02` — `b` (0/1/0/0)
```bash
!python train_embeddings.py --name abl_02_b --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_rank_embed --disable_transformer
```

### `A03` — `c` (0/0/1/0)
```bash
!python train_embeddings.py --name abl_03_c --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_type_embed --disable_transformer
```

### `A04` — `d` (0/0/0/1)
```bash
!python train_embeddings.py --name abl_04_d --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_type_embed --disable_rank_embed
```

### `A05` — `a+b` (1/1/0/0)
```bash
!python train_embeddings.py --name abl_05_ab --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_rank_embed --disable_transformer
```

### `A06` — `a+c` (1/0/1/0)
```bash
!python train_embeddings.py --name abl_06_ac --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_type_embed --disable_transformer
```

### `A07` — `a+d` (1/0/0/1)
```bash
!python train_embeddings.py --name abl_07_ad --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed
```

### `A08` — `b+c` (0/1/1/0)
```bash
!python train_embeddings.py --name abl_08_bc --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_transformer
```

### `A09` — `b+d` (0/1/0/1)
```bash
!python train_embeddings.py --name abl_09_bd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_rank_embed
```

### `A10` — `c+d` (0/0/1/1)
```bash
!python train_embeddings.py --name abl_10_cd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0 --disable_type_embed
```

### `A11` — `a+b+c` (1/1/1/0)
```bash
!python train_embeddings.py --name abl_11_abc --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_transformer
```

### `A12` — `a+b+d` (1/1/0/1)
```bash
!python train_embeddings.py --name abl_12_abd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_rank_embed
```

### `A13` — `a+c+d` (1/0/1/1)
```bash
!python train_embeddings.py --name abl_13_acd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01 --disable_type_embed
```

### `A14` — `b+c+d` (0/1/1/1)
```bash
!python train_embeddings.py --name abl_14_bcd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.0
```

### `A15` — `a+b+c+d` (1/1/1/1 — Full `enhanced-simple`)
```bash
!python train_embeddings.py --name abl_15_abcd --embeddings_file "$EMB_FILE" --output_dir "$OUT_DIR" --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --rerank_feat_noise 0.01
```

---

## Phần 5: Cell Python tự động tổng hợp bảng Markdown 16 cấu hình

Chạy cell này trên Kaggle sau khi Phần 3 (hoặc Phần 4) hoàn tất để tự động in ra bảng so sánh 16 cấu hình:

```python
import glob, os, re

out_dir = "/kaggle/working/es-ablation-16"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Run | Components | Base R@1 | Base mAP | Gal Best R@1 | ΔR@1 | Gal Best mAP | ΔmAP | Ctx Best R@1 |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")

for log_path in logs:
    run_name = os.path.basename(os.path.dirname(log_path)).split("_abl_")[-1]
    txt = open(log_path).read()

    comp_m = re.search(r"components=([^\s,)]+)", txt)
    comp = comp_m.group(1) if comp_m else "?"

    base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    b_r1, b_map = (float(base_m.group(1)), float(base_m.group(2))) if base_m else (0.0, 0.0)

    gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    ctx_rows = re.findall(r"\|\s*t2i-ctx\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)

    g_r1 = max((float(r[0]) for r in gal_rows), default=0.0)
    g_map = max((float(r[1]) for r in gal_rows), default=0.0)
    c_r1 = max((float(r[0]) for r in ctx_rows), default=0.0)

    print(
        f"| `{run_name}` | `{comp}` | {b_r1:.3f} | {b_map:.3f} | "
        f"{g_r1:.3f} | {g_r1 - b_r1:+.3f} | {g_map:.3f} | {g_map - b_map:+.3f} | {c_r1:.3f} |"
    )
```
