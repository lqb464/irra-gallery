# Áp dụng `enhanced-simple` Plug-and-Play trên 5 Baseline (`bs=256, 20 epoch`)

Quy trình 2 bước tách rời:
1. **Bước 1 (`scripts/export_embeddings.py`)**: Chạy backbone pretrained (đóng băng) **1 lần duy nhất** để xuất embedding train/test ra file `.pt` gọn nhẹ (và in sẵn bảng `t2i-base` để đối chiếu đúng checkpoint).
2. **Bước 2 (`train_embeddings.py`)**: Tất cả 5 baseline dùng chung **1 trainer `enhanced-simple` duy nhất**, chạy cực nhanh (~30–60 giây / 20 epoch trên GPU T4).

---

## Phần 0: Setup chung trên Kaggle

Gắn các Kaggle Dataset / Model cần dùng vào Notebook:
- Benchmark: `hoanggv/tbps-benchmark`
- IRRA: `hoanggv/irra-bs64-ckpt`
- CLIP-ITC: `hoanggv/clip-irra-rstp`, `hoanggv/clip-irra-icfg`, `hoanggv/clip-irra-cuhk`
- RDE: `hoanggv/tbps-rde-checkpoints`
- DM-Adapter: `hoanggv/tbps-dm-adapter-checkpoints`
- ITSELF: *(gắn dataset/model checkpoint ITSELF khi bạn upload xong)*

```python
!git clone --depth 1 -b main https://github.com/lqb464/irra-gallery.git /kaggle/working/irra-gallery
!git clone --depth 1 https://github.com/HoangVo-Prog/tbps-reranker.git /kaggle/working/tbps-reranker
%cd /kaggle/working/irra-gallery
!pip install -q ftfy regex prettytable easydict yacs pyyaml
```

Kiểm tra nhanh đường dẫn checkpoint thực tế trong `/kaggle/input`:
```bash
!find /kaggle/input -maxdepth 5 -name "*.pth" | sort
```

---

## Phần 1: Bước 1 — Xuất Embedding `.pt` cho 5 Baseline × 3 Dataset

> Lưu ý:
> - **Nên xuất xong bộ `.pt` rồi lưu thành 1 Kaggle Dataset riêng** (ví dụ `tbps-embeddings-pt`) để sau này chạy sweep/train lại trong vài giây mà không cần load lại backbone.
> - Nếu `configs.yaml` nằm cùng thư mục với `best.pth`, script sẽ tự đọc siêu tham số (`select_ratio`, `num_experts`, `only_global`, `img_size`...). Nếu không có `configs.yaml`, script tự suy ra từ `state_dict` (hoặc nhận override qua CLI).

Khai báo biến chung:
```bash
DATA_ROOT="/kaggle/input/datasets/hoanggv/tbps-benchmark/benchmark"
TBPS_REPO="/kaggle/working/tbps-reranker"
EMB_DIR="/kaggle/working/embeddings"
mkdir -p "$EMB_DIR"
```

### 1.1. `IRRA` (1 nhánh 512-d)
```bash
!python scripts/export_embeddings.py --baseline irra --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_rstp/best.pth --out "$EMB_DIR/irra_rstpreid.pt"
!python scripts/export_embeddings.py --baseline irra --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_cuhk/best.pth --out "$EMB_DIR/irra_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline irra --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_icfg/best.pth --out "$EMB_DIR/irra_icfgpedes.pt"
```

### 1.2. `CLIP-ITC` (1 nhánh 512-d, chạy trên code IRRA với `loss_names=itc`)
*(Kiểm tra lại path chính xác dưới `/kaggle/input/models/hoanggv/clip-irra-*` từ lệnh `find` ở Phần 0)*
```bash
!python scripts/export_embeddings.py --baseline clip --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-rstp/pytorch/default/1 --out "$EMB_DIR/clip_rstpreid.pt"
!python scripts/export_embeddings.py --baseline clip --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-cuhk/pytorch/default/1 --out "$EMB_DIR/clip_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline clip --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-icfg/pytorch/default/1 --out "$EMB_DIR/clip_icfgpedes.pt"
```

### 1.3. `RDE` (2 nhánh: BGE 512-d + TSE 1024-d, `base = 0.5*BGE + 0.5*TSE`)
*(Điền đúng tên subfolder từng dataset trong `tbps-rde-checkpoints` từ lệnh `find` ở Phần 0)*
```bash
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_RSTP_CKPT> --out "$EMB_DIR/rde_rstpreid.pt"
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_CUHK_CKPT> --out "$EMB_DIR/rde_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_ICFG_CKPT> --out "$EMB_DIR/rde_icfgpedes.pt"
```

### 1.4. `DM-Adapter` (1 nhánh 512-d MoE)
*(Điền đúng tên subfolder từng dataset trong `tbps-dm-adapter-checkpoints` từ lệnh `find` ở Phần 0)*
```bash
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_RSTP_CKPT> --out "$EMB_DIR/dm_adapter_rstpreid.pt"
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_CUHK_CKPT> --out "$EMB_DIR/dm_adapter_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_ICFG_CKPT> --out "$EMB_DIR/dm_adapter_icfgpedes.pt"
```

### 1.5. `ITSELF` (tự nhận biết `only_global` 512-d hoặc `global+grab` 512+4096-d từ checkpoint)
```bash
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt <PATH_TO_ITSELF_RSTP_CKPT> --out "$EMB_DIR/itself_rstpreid.pt"
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_ITSELF_CUHK_CKPT> --out "$EMB_DIR/itself_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_ITSELF_ICFG_CKPT> --out "$EMB_DIR/itself_icfgpedes.pt"
```

---

## Phần 2: Pha 1 — Sweep nhanh cho `batch_size=256, num_epoch=20` trên `RSTPReid`

> Ở `Enhanced Simple` cũ (`bs=64, 10 ep`), tổng số bước gradient là ~`481 × 10 = 4.810` bước và LR tối ưu là `2e-5`.
> Khi chuyển sang `bs=256, 20 ep`, tổng số bước giảm một nửa (~`121 × 20 = 2.420` bước) và batch lớn gấp 4 lần → theo quy luật scale LR ($\sqrt{4}=2$), vùng LR tối ưu nằm quanh `4e-5`.

Chạy 5 cấu hình gọn (~3–4 phút tổng cộng) trên `RSTPReid` để chốt **1 bộ siêu tham số duy nhất** cho Pha 2:

```bash
OUT_DIR="/kaggle/working/es-multi-baseline-outputs"
```

### S1. IRRA — `AdamW lr=2e-5, K=10, α=0.2` (giữ nguyên LR của H2 để làm mốc)
```bash
!python train_embeddings.py \
  --name sweep_S1_irra_lr2e5_k10 \
  --embeddings_file "$EMB_DIR/irra_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 2e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### S2. IRRA — `AdamW lr=4e-5, K=10, α=0.2` (ứng viên chính, scale theo `bs=256`)
```bash
!python train_embeddings.py \
  --name sweep_S2_irra_lr4e5_k10 \
  --embeddings_file "$EMB_DIR/irra_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### S3. IRRA — `AdamW lr=6e-5, K=10, α=0.2` (kiểm tra cận trên của LR)
```bash
!python train_embeddings.py \
  --name sweep_S3_irra_lr6e5_k10 \
  --embeddings_file "$EMB_DIR/irra_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 6e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### S4. IRRA — `AdamW lr=4e-5, K=20, α=0.3` (kiểm tra Top-K rộng hơn + giữ thêm điểm gốc)
```bash
!python train_embeddings.py \
  --name sweep_S4_irra_lr4e5_k20_a03 \
  --embeddings_file "$EMB_DIR/irra_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 20 --memory_layers 1 \
  --rerank_alpha 0.3 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

### S5a & S5b. Kiểm chứng kiến trúc đa nhánh trên `RDE` (`concat_proj` vs `global_only`)
*(Thay `--lr` bằng mức tốt nhất từ S1–S3 trước khi chạy)*
```bash
!python train_embeddings.py \
  --name sweep_S5a_rde_concat_proj \
  --embeddings_file "$EMB_DIR/rde_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --branch_mode concat_proj \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05

!python train_embeddings.py \
  --name sweep_S5b_rde_global_only \
  --embeddings_file "$EMB_DIR/rde_rstpreid.pt" \
  --output_dir "$OUT_DIR" \
  --branch_mode global_only \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

---

## Phần 3: Pha 2 — Chạy đồng bộ 15 Run chính (5 Baseline × 3 Dataset)

Sau khi chọn được **1 config thắng từ Pha 1** (cập nhật `BEST_LR`, `BEST_K`, `BEST_ALPHA`, `BEST_BRANCH_MODE` bên dưới nếu khác mặc định), chạy vòng lặp đồng bộ cho toàn bộ ma trận `5 baseline × 3 dataset`:

```bash
BEST_LR="4e-5"
BEST_K="10"
BEST_ALPHA="0.2"
BEST_BRANCH_MODE="auto"
OUT_DIR="/kaggle/working/es-multi-baseline-final"

for BASELINE in irra clip rde dm_adapter itself; do
  for DS in rstpreid cuhkpedes icfgpedes; do
    EMB_PATH="$EMB_DIR/${BASELINE}_${DS}.pt"
    if [ ! -f "$EMB_PATH" ]; then
      echo "[SKIP] Missing $EMB_PATH"
      continue
    fi
    echo "=== Running enhanced-simple: $BASELINE on $DS ==="
    python train_embeddings.py \
      --name "es_${BASELINE}_${DS}_bs256_ep20" \
      --embeddings_file "$EMB_PATH" \
      --output_dir "$OUT_DIR" \
      --branch_mode "$BEST_BRANCH_MODE" \
      --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
      --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 \
      --candidate_topk "$BEST_K" --memory_layers 1 \
      --rerank_alpha "$BEST_ALPHA" --rerank_temperature 0.07 \
      --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
      --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
  done
done
```

### Mẫu bảng tổng hợp kết quả (`t2i-base` vs `t2i-gallery`)

| Baseline | Branch Mode | RSTPReid (Base → +ES R@1 / mAP) | CUHK-PEDES (Base → +ES R@1 / mAP) | ICFG-PEDES (Base → +ES R@1 / mAP) |
|---|---|---:|---:|---:|
| IRRA | 512-d | — | — | — |
| CLIP-ITC | 512-d | — | — | — |
| DM-Adapter | 512-d | — | — | — |
| RDE | 512+1024 → 512 | — | — | — |
| ITSELF | 512 (+4096) | — | — | — |
