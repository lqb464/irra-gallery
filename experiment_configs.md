# Toàn bộ Hướng dẫn & Config Thực nghiệm `enhanced-simple` (`bs=256, 20 epoch`)

> File hợp nhất duy nhất cho toàn bộ lộ trình thực nghiệm trên Kaggle — từ xuất embedding `.pt`, sweep LR, **Ablation 16 cấu hình ($2^4$)**, **Độ nhạy Top-K**, **5 Baseline × 3 Dataset**, đến **Cross-Dataset (4A / 4B / 4C)** — mọi lần chạy đều tích hợp sẵn **`--alpha_sweep` (`0.0 → 1.0`, bước `0.1`)**.

## Mục lục & Lộ trình thực nghiệm chuẩn

```
[Phần 0] Setup Kaggle + Xuất 15 file .pt (5 baseline × 3 dataset) + Chốt BEST_LR cho bs=256, 20ep
    │
    ▼
[Phần 1] Component Ablation Study: 16 cấu hình (a, b, c, d) + α-sweep
    │
    ▼
[Phần 2] Top-K Sensitivity Analysis: K ∈ {5, 10, 20, 50, 100, 256, eval_all} + α-sweep + latency
    │
    ▼
[Phần 3] Bảng kết quả chính: 5 Baseline × 3 Dataset (15 run) + α-sweep
    │
    ▼
[Phần 4] Cross-Dataset Generalization: cả 3 kịch bản (4A / 4B / 4C) + α-sweep
    │
    ▼
[Phần 5] (Tiện ích) Quét lại α độc lập bằng --eval_only trên bất kỳ best.pth nào (~2–5s)
```

### Chạy nhanh bằng Notebook Kaggle (`notebooks/` — mỗi phần 1 Save & Run All)

| Phần | Notebook | Input cần gắn trên Kaggle | Output chính |
|---|---|---|---|
| **Phần 0** | [00_export_embeddings_and_lr_sweep.ipynb](notebooks/00_export_embeddings_and_lr_sweep.ipynb) | `tbps-benchmark` + các checkpoint baseline | `/kaggle/working/embeddings/*.pt` + `phase0_summary.md` |
| **Phần 1** | [01_ablation_16_configs.ipynb](notebooks/01_ablation_16_configs.ipynb) | Output Notebook 00 (chứa `irra_rstpreid.pt`) | `ablation_16_summary.md` |
| **Phần 2** | [02_topk_sensitivity.ipynb](notebooks/02_topk_sensitivity.ipynb) | Output Notebook 00 (chứa `irra_rstpreid.pt`) | `topk_sensitivity_summary.md` |
| **Phần 3** | [03_multi_baseline_5x3.ipynb](notebooks/03_multi_baseline_5x3.ipynb) | Output Notebook 00 (chứa toàn bộ `.pt`) | `multi_baseline_5x3_summary.md` + `best.pth` 5×3 |
| **Phần 4** | [04_cross_dataset_4A_4B_4C.ipynb](notebooks/04_cross_dataset_4A_4B_4C.ipynb) | `tbps-benchmark` + ckpt gốc + Output Notebook 00 & 03 | `cross_dataset_summary.md` (4A / 4B / 4C) |

> **Lưu ý về `--alpha_sweep` & `--alpha_sweep_each_epoch`**:
> - Khi `--rerank_alpha` cố định (vd `0.2`), hàm loss lúc train tối ưu trực tiếp trên `ctx_scores` (không phụ thuộc vào $\alpha$), nên `--alpha_sweep` chỉ tính lại ở bước eval trên `best.pth` (~2–5 giây).
> - Bật thêm `--alpha_sweep_each_epoch` trên `RSTPReid` / `CUHK-PEDES` rất nhanh (~5–40 giây cả 20 epoch) để xem luôn **đỉnh theo từng epoch cho từng $\alpha$**. Riêng `ICFG-PEDES` ($19,848 \times 19,848$) chỉ nên dùng `--alpha_sweep` ở cuối `best.pth`.

---

## Phần 0: Setup Kaggle, Xuất Embedding `.pt` & Chốt `LR`

### 0.0. Setup môi trường Kaggle
Gắn các Kaggle Dataset / Model vào Notebook:
- Benchmark: `hoanggv/tbps-benchmark`
- IRRA: `hoanggv/irra-bs64-ckpt`
- CLIP-ITC: `hoanggv/clip-irra-rstp`, `hoanggv/clip-irra-icfg`, `hoanggv/clip-irra-cuhk`
- RDE: `hoanggv/tbps-rde-checkpoints`
- DM-Adapter: `hoanggv/tbps-dm-adapter-checkpoints`
- ITSELF: tự động tải từ HuggingFace (`GenAI4ELab/itself-rstp`, `GenAI4ELab/itself-cuhk`, `GenAI4ELab/itself-icfg`) — không cần gắn trên Kaggle

```python
!git clone --depth 1 -b main https://github.com/lqb464/irra-gallery.git /kaggle/working/irra-gallery
!git clone --depth 1 https://github.com/HoangVo-Prog/tbps-reranker.git /kaggle/working/tbps-reranker
%cd /kaggle/working/irra-gallery
!pip install -q ftfy regex prettytable easydict yacs pyyaml huggingface_hub
```

Kiểm tra đường dẫn file `.pth` thực tế trong `/kaggle/input`:
```bash
!find /kaggle/input -maxdepth 5 -name "*.pth" | sort
```

### 0.1. Xuất 15 file `.pt` cho 5 Baseline × 3 Dataset
*(Khuyên xuất xong thì lưu thư mục `/kaggle/working/embeddings` thành 1 Kaggle Dataset riêng để các Notebook sau dùng lại ngay.)*

```bash
DATA_ROOT="/kaggle/input/datasets/hoanggv/tbps-benchmark/benchmark"
TBPS_REPO="/kaggle/working/tbps-reranker"
EMB_DIR="/kaggle/working/embeddings"
mkdir -p "$EMB_DIR"
```

#### IRRA (1 nhánh 512-d)
```bash
!python scripts/export_embeddings.py --baseline irra --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_rstp/best.pth --out "$EMB_DIR/irra_rstpreid.pt"
!python scripts/export_embeddings.py --baseline irra --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_cuhk/best.pth --out "$EMB_DIR/irra_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline irra --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_icfg/best.pth --out "$EMB_DIR/irra_icfgpedes.pt"
```

#### CLIP-ITC (1 nhánh 512-d, chạy trên code IRRA tắt MLM/ID)
*(Kiểm tra path thực tế dưới `/kaggle/input/models/hoanggv/clip-irra-*` từ lệnh `find` ở trên)*
```bash
!python scripts/export_embeddings.py --baseline clip --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-rstp/pytorch/default/1 --out "$EMB_DIR/clip_rstpreid.pt"
!python scripts/export_embeddings.py --baseline clip --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-cuhk/pytorch/default/1 --out "$EMB_DIR/clip_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline clip --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt /kaggle/input/models/hoanggv/clip-irra-icfg/pytorch/default/1 --out "$EMB_DIR/clip_icfgpedes.pt"
```

#### RDE (2 nhánh: BGE 512-d + TSE 1024-d, `base = 0.5*BGE + 0.5*TSE`)
```bash
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_RSTP_CKPT> --out "$EMB_DIR/rde_rstpreid.pt"
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_CUHK_CKPT> --out "$EMB_DIR/rde_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline rde --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_RDE_ICFG_CKPT> --out "$EMB_DIR/rde_icfgpedes.pt"
```

#### DM-Adapter (1 nhánh 512-d MoE)
```bash
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_RSTP_CKPT> --out "$EMB_DIR/dm_adapter_rstpreid.pt"
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_CUHK_CKPT> --out "$EMB_DIR/dm_adapter_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline dm-adapter --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt <PATH_TO_DM_ICFG_CKPT> --out "$EMB_DIR/dm_adapter_icfgpedes.pt"
```

#### ITSELF (tự động tải `best.pth` từ HuggingFace và tự nhận diện `only_global` / `global+grab`)
```bash
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name RSTPReid   --root_dir "$DATA_ROOT" --ckpt https://huggingface.co/GenAI4ELab/itself-rstp --out "$EMB_DIR/itself_rstpreid.pt"
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name CUHK-PEDES --root_dir "$DATA_ROOT" --ckpt https://huggingface.co/GenAI4ELab/itself-cuhk --out "$EMB_DIR/itself_cuhkpedes.pt"
!python scripts/export_embeddings.py --baseline itself --tbps_repo "$TBPS_REPO" --dataset_name ICFG-PEDES --root_dir "$DATA_ROOT" --ckpt https://huggingface.co/GenAI4ELab/itself-icfg --out "$EMB_DIR/itself_icfgpedes.pt"
```

### 0.2. Chốt `BEST_LR` cho `batch_size=256, 20 epoch` (trên `IRRA + RSTPReid`) + Kiểm chứng `RDE`
*(Vì chuyển từ `bs=64, 10ep` sang `bs=256, 20ep`, tổng bước giảm nửa và batch tăng 4×, nên LR tối ưu thường dịch từ `2e-5` lên quanh `4e-5`.)*

```bash
%%bash
EMB_DIR="/kaggle/working/embeddings"
OUT_DIR="/kaggle/working/es-phase0-lr-sweep"

for LR in 2e-5 4e-5 6e-5; do
  python train_embeddings.py \
    --name "p0_irra_lr_${LR}" \
    --embeddings_file "$EMB_DIR/irra_rstpreid.pt" \
    --output_dir "$OUT_DIR" \
    --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
    --optimizer AdamW --lr "$LR" --lr_factor 5 --weight_decay 1e-3 \
    --candidate_topk 10 --memory_layers 1 \
    --rerank_alpha 0.2 --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --alpha_sweep_each_epoch
done
```

Kiểm chứng nhanh cách ghép đa nhánh trên `RDE` (`concat_proj` 1536→512 vs `global_only` 512) ở `BEST_LR` vừa tìm được:
```bash
%%bash
EMB_DIR="/kaggle/working/embeddings"
OUT_DIR="/kaggle/working/es-phase0-lr-sweep"
BEST_LR="4e-5"

for MODE in concat_proj global_only; do
  python train_embeddings.py \
    --name "p0_rde_${MODE}" \
    --embeddings_file "$EMB_DIR/rde_rstpreid.pt" \
    --output_dir "$OUT_DIR" \
    --branch_mode "$MODE" \
    --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
    --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 \
    --candidate_topk 10 --memory_layers 1 \
    --rerank_alpha 0.2 --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --alpha_sweep_each_epoch
done
```

---

## Phần 1: Component Ablation Study — 16 Cấu hình ($2^4$)

Kiểm chứng đóng góp độc lập và tương tác của 4 thành phần:
- **(a) Feature Noise + L2-Renorm**: `--rerank_feat_noise 0.01` (ON) vs `0.0` (OFF). *(Embedding `.pt` đã L2-norm sẵn; bật `(a)` là bật nhiễu Gaussian + L2-renorm khi train để chống học vẹt.)*
- **(b) Modality Type Embedding**: mặc định ON (`+1,024` params) vs `--disable_type_embed` (OFF).
- **(c) Rank Embedding (+ Rank Dropout 0.5)**: mặc định ON (`+5,632` params với `K=10`) vs `--disable_rank_embed` (OFF).
- **(d) Transformer Encoder Block (1L Pre-LN)**: `--memory_layers 1` (`+2,103,808` params) vs `--disable_transformer` (OFF — giữ nguyên khung cố định `LayerNorm → out_proj → L2-norm → Cosine` làm mốc chiếu tuyến tính độc lập `263,680` params).

### Bảng tra cứu 16 cấu hình (`A00`–`A15`)

| Mã | Tổ hợp | (a) Noise | (b) Type | (c) Rank | (d) Trans | Tham số (`512-d, K=10`) |
|---|---|:-:|:-:|:-:|:-:|---:|
| `A00` | `none` | OFF | OFF | OFF | OFF | `263,680` |
| `A01` | `a` | ON | OFF | OFF | OFF | `263,680` |
| `A02` | `b` | OFF | ON | OFF | OFF | `264,704` |
| `A03` | `c` | OFF | OFF | ON | OFF | `269,312` |
| `A04` | `d` | OFF | OFF | OFF | ON | `2,367,488` |
| `A05` | `a+b` | ON | ON | OFF | OFF | `264,704` |
| `A06` | `a+c` | ON | OFF | ON | OFF | `269,312` |
| `A07` | `a+d` | ON | OFF | OFF | ON | `2,367,488` |
| `A08` | `b+c` | OFF | ON | ON | OFF | `270,336` |
| `A09` | `b+d` | OFF | ON | OFF | ON | `2,368,512` |
| `A10` | `c+d` | OFF | OFF | ON | ON | `2,373,120` |
| `A11` | `a+b+c` | ON | ON | ON | OFF | `270,336` |
| `A12` | `a+b+d` | ON | ON | OFF | ON | `2,368,512` |
| `A13` | `a+c+d` | ON | OFF | ON | ON | `2,373,120` |
| `A14` | `b+c+d` | OFF | ON | ON | ON | `2,374,144` |
| `A15` | `a+b+c+d` | ON | ON | ON | ON | `2,374,144` |

### 1.1. Script tự động chạy trọn bộ 16 cấu hình (kèm `--alpha_sweep`)
```bash
%%bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-ablation-16"
BEST_LR="4e-5"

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
    --candidate_topk 10 --memory_layers 1 \
    --rerank_alpha 0.2 --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_label_smoothing 0.05 \
    --rerank_feat_noise "$NOISE" $FLAGS \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --alpha_sweep_each_epoch
done
```

### 1.2. 16 lệnh riêng lẻ (khi cần chạy rời từng run)
```bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-ablation-16"
BEST_LR="4e-5"
COMMON="--embeddings_file $EMB_FILE --output_dir $OUT_DIR --batch_size 256 --num_epoch 20 --warmup_epochs 2 --optimizer AdamW --lr $BEST_LR --lr_factor 5 --weight_decay 1e-3 --candidate_topk 10 --memory_layers 1 --rerank_alpha 0.2 --rerank_temperature 0.07 --rerank_dropout 0.3 --rank_embed_dropout 0.5 --rerank_label_smoothing 0.05 --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1"
```
```bash
!python train_embeddings.py --name abl_00_none $COMMON --rerank_feat_noise 0.0  --disable_type_embed --disable_rank_embed --disable_transformer
!python train_embeddings.py --name abl_01_a    $COMMON --rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed --disable_transformer
!python train_embeddings.py --name abl_02_b    $COMMON --rerank_feat_noise 0.0  --disable_rank_embed --disable_transformer
!python train_embeddings.py --name abl_03_c    $COMMON --rerank_feat_noise 0.0  --disable_type_embed --disable_transformer
!python train_embeddings.py --name abl_04_d    $COMMON --rerank_feat_noise 0.0  --disable_type_embed --disable_rank_embed
!python train_embeddings.py --name abl_05_ab   $COMMON --rerank_feat_noise 0.01 --disable_rank_embed --disable_transformer
!python train_embeddings.py --name abl_06_ac   $COMMON --rerank_feat_noise 0.01 --disable_type_embed --disable_transformer
!python train_embeddings.py --name abl_07_ad   $COMMON --rerank_feat_noise 0.01 --disable_type_embed --disable_rank_embed
!python train_embeddings.py --name abl_08_bc   $COMMON --rerank_feat_noise 0.0  --disable_transformer
!python train_embeddings.py --name abl_09_bd   $COMMON --rerank_feat_noise 0.0  --disable_rank_embed
!python train_embeddings.py --name abl_10_cd   $COMMON --rerank_feat_noise 0.0  --disable_type_embed
!python train_embeddings.py --name abl_11_abc  $COMMON --rerank_feat_noise 0.01 --disable_transformer
!python train_embeddings.py --name abl_12_abd  $COMMON --rerank_feat_noise 0.01 --disable_rank_embed
!python train_embeddings.py --name abl_13_acd  $COMMON --rerank_feat_noise 0.01 --disable_type_embed
!python train_embeddings.py --name abl_14_bcd  $COMMON --rerank_feat_noise 0.0
!python train_embeddings.py --name abl_15_abcd $COMMON --rerank_feat_noise 0.01
```

### 1.3. Cell Python tổng hợp bảng Ablation 16 dòng
```python
import glob, os, re

out_dir = "/kaggle/working/es-ablation-16"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Run | Components | Base R@1 | Gal Best R@1 | ΔR@1 | Gal Best mAP | ΔmAP | Best R@1 (α) | Best mAP (α) |")
print("|---|---|---:|---:|---:|---:|---:|---|---|")

for log_path in logs:
    run_name = os.path.basename(os.path.dirname(log_path))
    txt = open(log_path).read()
    comp = (re.search(r"components=([^\s,)]+)", txt) or [None, "?"])[1]
    base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    b_r1, b_map = (float(base_m.group(1)), float(base_m.group(2))) if base_m else (0.0, 0.0)
    gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    g_r1 = max((float(r[0]) for r in gal_rows), default=0.0)
    g_map = max((float(r[1]) for r in gal_rows), default=0.0)
    am = re.search(
        r"Alpha sweep best .*?\| best R@1=([\d.]+) \(alpha=([\d.]+),.*?\| best mAP=([\d.]+) \(alpha=([\d.]+),",
        txt,
    )
    a_r1 = f"{float(am.group(1)):.3f} (`{am.group(2)}`)" if am else "—"
    a_map = f"{float(am.group(3)):.3f} (`{am.group(4)}`)" if am else "—"
    print(f"| `{run_name}` | `{comp}` | {b_r1:.3f} | {g_r1:.3f} | {g_r1 - b_r1:+.3f} | {g_map:.3f} | {g_map - b_map:+.3f} | {a_r1} | {a_map} |")
```

---

## Phần 2: Hyperparameter Sensitivity Analysis — Top-K (`K = 5, 10, 20, 50, 100, 256, all`)

> **Thuật ngữ chuẩn**: Khảo sát sự thay đổi của $K$ là **Hyperparameter Sensitivity Analysis** (nằm cùng chương *Ablation Study & Hyperparameter Analysis*).
> **Giới hạn VRAM $O((K+1)^2)$**:
> - `K = 5, 10, 20, 50, 100`: chạy thẳng ở `bs=256`, `--grad_accum_steps 1`.
> - `K = 256`: dùng `--grad_accum_steps 4` (micro-batch 64, effective `bs=256` giữ nguyên).
> - `K = all` khi **train** (`18,505`–`34,674` ảnh): ma trận attention 8-head tốn ~11–38 GB cho riêng 1 query → bất khả thi trên T4 16GB (chứng minh lý do bắt buộc lọc Top-K).
> - `K = all` khi **eval** (`--candidate_topk 100 --eval_candidate_topk all`): chạy mượt trên `RSTPReid` ($N_{test}=1,000$) / `CUHK-PEDES` ($N_{test}=3,074$) nhờ adaptive chunking.

### 2.1. Script tự động chạy toàn bộ dải Top-K (kèm `--alpha_sweep`)
```bash
%%bash
EMB_FILE="/kaggle/working/embeddings/irra_rstpreid.pt"
OUT_DIR="/kaggle/working/es-topk-sensitivity"
BEST_LR="4e-5"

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
    --rerank_alpha 0.2 --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --alpha_sweep_each_epoch
done
```

### 2.2. *(Tùy chọn)* Đối chiếu `K_train = all` khi tắt Transformer (`--disable_transformer`)
```bash
!python train_embeddings.py \
  --name topk_all_notrans \
  --embeddings_file /kaggle/working/embeddings/irra_rstpreid.pt \
  --output_dir /kaggle/working/es-topk-sensitivity \
  --batch_size 256 --grad_accum_steps 16 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk all --eval_candidate_topk all --disable_transformer \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
  --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1
```

### 2.3. Cell Python tổng hợp bảng Top-K (kèm `ms/query` và `Best α`)
```python
import glob, os, re

out_dir = "/kaggle/working/es-topk-sensitivity"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Run | train_K | eval_K | Base R@1 | Base R@10 | Base mAP | Gal R@1 | Gal R@10 | Gal mAP | ΔR@1 | ΔmAP | ms/q | Best R@1 (α) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

for log_path in logs:
    run_name = os.path.basename(os.path.dirname(log_path))
    txt = open(log_path).read()
    tk = (re.search(r"train_K=(\d+)", txt) or [None, "?"])[1]
    ek = (re.search(r"eval_K=(\d+)", txt) or [None, "?"])[1]
    base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", txt)
    b_r1, b_r10, b_map = (float(base_m.group(1)), float(base_m.group(2)), float(base_m.group(3))) if base_m else (0.0, 0.0, 0.0)
    gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", txt)
    best_r1_row = max(gal_rows, key=lambda r: float(r[0])) if gal_rows else ("0", "0", "0", "0")
    best_map = max((float(r[3]) for r in gal_rows), default=0.0)
    ms_vals = [float(x) for x in re.findall(r"rerank_ms/q=([\d.]+)", txt)]
    avg_ms = sum(ms_vals) / len(ms_vals) if ms_vals else 0.0
    am = re.search(r"Alpha sweep best .*?\| best R@1=([\d.]+) \(alpha=([\d.]+),", txt)
    a_r1 = f"{float(am.group(1)):.3f} (`{am.group(2)}`)" if am else "—"
    g_r1, g_r10 = float(best_r1_row[0]), float(best_r1_row[2])
    print(f"| `{run_name}` | {tk} | {ek} | {b_r1:.3f} | {b_r10:.3f} | {b_map:.3f} | {g_r1:.3f} | {g_r10:.3f} | {best_map:.3f} | {g_r1 - b_r1:+.3f} | {best_map - b_map:+.3f} | {avg_ms:.3f} | {a_r1} |")
```

---

## Phần 3: Bảng kết quả chính — 5 Baseline × 3 Dataset (15 Run)

Cập nhật `BEST_LR`, `BEST_K`, `BEST_ALPHA` đã chốt từ Phần 0–2 rồi chạy vòng lặp đồng bộ cho toàn bộ ma trận `5 baseline × 3 dataset`:

```bash
%%bash
EMB_DIR="/kaggle/working/embeddings"
OUT_DIR="/kaggle/working/es-multi-baseline-final"
BEST_LR="4e-5"
BEST_K="10"
BEST_ALPHA="0.2"
BEST_BRANCH_MODE="auto"

for BASELINE in irra clip rde dm_adapter itself; do
  for DS in rstpreid cuhkpedes icfgpedes; do
    EMB_PATH="$EMB_DIR/${BASELINE}_${DS}.pt"
    if [ ! -f "$EMB_PATH" ]; then
      echo "[SKIP] Missing $EMB_PATH"
      continue
    fi
    EACH_EP_FLAG=""
    if [ "$DS" != "icfgpedes" ]; then
      EACH_EP_FLAG="--alpha_sweep_each_epoch"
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
      --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
      --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
      $EACH_EP_FLAG
  done
done
```

### Cell Python tổng hợp bảng chính `5 × 3`
```python
import glob, os, re

out_dir = "/kaggle/working/es-multi-baseline-final"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Baseline_Dataset | Base R@1 | Base mAP | Gal R@1 | ΔR@1 | Gal mAP | ΔmAP | Sweep Best R@1 (α) | Sweep Best mAP (α) |")
print("|---|---:|---:|---:|---:|---:|---:|---|---|")

for log_path in logs:
    group_dir = os.path.basename(os.path.dirname(os.path.dirname(log_path)))
    txt = open(log_path).read()
    base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    b_r1, b_map = (float(base_m.group(1)), float(base_m.group(2))) if base_m else (0.0, 0.0)
    gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
    g_r1 = max((float(r[0]) for r in gal_rows), default=0.0)
    g_map = max((float(r[1]) for r in gal_rows), default=0.0)
    am = re.search(
        r"Alpha sweep best .*?\| best R@1=([\d.]+) \(alpha=([\d.]+),.*?\| best mAP=([\d.]+) \(alpha=([\d.]+),",
        txt,
    )
    a_r1 = f"{float(am.group(1)):.3f} (`{am.group(2)}`)" if am else "—"
    a_map = f"{float(am.group(3)):.3f} (`{am.group(4)}`)" if am else "—"
    print(f"| `{group_dir}` | {b_r1:.3f} | {b_map:.3f} | {g_r1:.3f} | {g_r1 - b_r1:+.3f} | {g_map:.3f} | {g_map - b_map:+.3f} | {a_r1} | {a_map} |")
```

---

## Phần 4: Cross-Dataset / Cross-Domain (`A → B`) — Đủ 3 Kịch bản (`4A`, `4B`, `4C`)

| Kịch bản | Backbone | Reranker (`GalleryContext`) | Eval trên | Ý nghĩa khoa học |
|---|---|---|---|---|
| **4A (True Zero-Shot Cross-Domain)** | Train trên **A** | Train trên **A** | Test **B** | Zero-shot hoàn toàn: cả backbone lẫn reranker đều chưa thấy miền B |
| **4B (Reranker Transfer Only)** | Train trên **B** | Train trên **A** | Test **B** | Chứng minh reranker học quy luật xếp hạng tổng quát (domain-agnostic) trên bất kỳ backbone nào |
| **4C (Lightweight Post-Hoc Adaptation)** | Train trên **A** (đóng băng) | Train nhẹ trên **Train B** (2.37M params) | Test **B** | Thích nghi miền siêu nhẹ (~1 phút, không cần sửa/finetune backbone A) |

### 4A. True Zero-Shot Cross-Domain (Backbone A + Reranker A → Test B)
**Bước 4A.1**: Dùng checkpoint của **tập A** xuất mỗi tập **test B** (`--test_only --source_dataset <A>`):
```bash
%%bash
DATA_ROOT="/kaggle/input/datasets/hoanggv/tbps-benchmark/benchmark"
XD_EMB="/kaggle/working/embeddings_xd"
mkdir -p "$XD_EMB"

# Ví dụ với IRRA (thay --baseline / --tbps_repo / --ckpt tương ứng nếu chạy cho CLIP/RDE/DM-Adapter/ITSELF)
CKPT_CUHK="/kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_cuhk/best.pth"
CKPT_ICFG="/kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_icfg/best.pth"
CKPT_RSTP="/kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_rstp/best.pth"

python scripts/export_embeddings.py --baseline irra --source_dataset CUHK-PEDES --dataset_name RSTPReid   --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_CUHK" --out "$XD_EMB/irra_cuhk_to_rstp_test.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset CUHK-PEDES --dataset_name ICFG-PEDES --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_CUHK" --out "$XD_EMB/irra_cuhk_to_icfg_test.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset ICFG-PEDES --dataset_name RSTPReid   --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_ICFG" --out "$XD_EMB/irra_icfg_to_rstp_test.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset ICFG-PEDES --dataset_name CUHK-PEDES --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_ICFG" --out "$XD_EMB/irra_icfg_to_cuhk_test.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset RSTPReid   --dataset_name CUHK-PEDES --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_RSTP" --out "$XD_EMB/irra_rstp_to_cuhk_test.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset RSTPReid   --dataset_name ICFG-PEDES --test_only --root_dir "$DATA_ROOT" --ckpt "$CKPT_RSTP" --out "$XD_EMB/irra_rstp_to_icfg_test.pt"
```

**Bước 4A.2**: Lấy `best.pth` reranker đã train trên **A** (ở Phần 3) eval zero-shot trên tập test B + `--alpha_sweep`:
```bash
%%bash
XD_EMB="/kaggle/working/embeddings_xd"
CKPT_ROOT="/kaggle/working/es-multi-baseline-final"
OUT_DIR="/kaggle/working/es-cross-domain-4A"

PAIRS=(
  "cuhkpedes|cuhk_to_rstp"
  "cuhkpedes|cuhk_to_icfg"
  "icfgpedes|icfg_to_rstp"
  "icfgpedes|icfg_to_cuhk"
  "rstpreid|rstp_to_cuhk"
  "rstpreid|rstp_to_icfg"
)

for P in "${PAIRS[@]}"; do
  IFS="|" read -r SRC_DS TAG <<< "$P"
  RERANK_CKPT=$(ls -td "$CKPT_ROOT"/*/*"es_irra_${SRC_DS}_"*/best.pth 2>/dev/null | head -n 1)
  EMB_PATH="$XD_EMB/irra_${TAG}_test.pt"
  if [ -z "$RERANK_CKPT" ] || [ ! -f "$EMB_PATH" ]; then
    echo "[SKIP] $TAG"
    continue
  fi
  python train_embeddings.py \
    --name "xd4A_irra_${TAG}" \
    --embeddings_file "$EMB_PATH" \
    --ckpt "$RERANK_CKPT" \
    --eval_only \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --output_dir "$OUT_DIR"
done
```

### 4B. Reranker Transfer Only (Backbone B + Reranker A → Test B)
*(Dùng lại 100% các file `.pt` in-domain ở Phần 0 và `best.pth` ở Phần 3 — **không cần export lại bất kỳ embedding nào**.)*
```bash
%%bash
EMB_DIR="/kaggle/working/embeddings"
CKPT_ROOT="/kaggle/working/es-multi-baseline-final"
OUT_DIR="/kaggle/working/es-cross-domain-4B"

# Chạy cho bất kỳ baseline nào (ví dụ irra; có thể lặp thêm clip rde dm_adapter itself)
for BASELINE in irra; do
  for SRC_DS in rstpreid cuhkpedes icfgpedes; do
    RERANK_CKPT=$(ls -td "$CKPT_ROOT"/*/*"es_${BASELINE}_${SRC_DS}_"*/best.pth 2>/dev/null | head -n 1)
    [ -z "$RERANK_CKPT" ] && continue
    for TGT_DS in rstpreid cuhkpedes icfgpedes; do
      [ "$SRC_DS" = "$TGT_DS" ] && continue
      EMB_PATH="$EMB_DIR/${BASELINE}_${TGT_DS}.pt"
      [ ! -f "$EMB_PATH" ] && continue
      echo "=== 4B Transfer: $BASELINE reranker($SRC_DS) -> test($TGT_DS) ==="
      python train_embeddings.py \
        --name "xd4B_${BASELINE}_${SRC_DS}_to_${TGT_DS}" \
        --embeddings_file "$EMB_PATH" \
        --ckpt "$RERANK_CKPT" \
        --eval_only \
        --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
        --output_dir "$OUT_DIR"
    done
  done
done
```

### 4C. Lightweight Post-Hoc Adaptation (Backbone A đóng băng + Train nhẹ Reranker trên B → Test B)
**Bước 4C.1**: Xuất **cả Train + Test của tập B** bằng **backbone tập A** (bỏ `--test_only`, giữ `--source_dataset A`):
```bash
%%bash
DATA_ROOT="/kaggle/input/datasets/hoanggv/tbps-benchmark/benchmark"
XD_EMB_FULL="/kaggle/working/embeddings_xd_full"
mkdir -p "$XD_EMB_FULL"

CKPT_CUHK="/kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_cuhk/best.pth"
CKPT_ICFG="/kaggle/input/datasets/hoanggv/irra-bs64-ckpt/irra_icfg/best.pth"

python scripts/export_embeddings.py --baseline irra --source_dataset CUHK-PEDES --dataset_name RSTPReid --root_dir "$DATA_ROOT" --ckpt "$CKPT_CUHK" --out "$XD_EMB_FULL/irra_cuhk_on_rstp_full.pt"
python scripts/export_embeddings.py --baseline irra --source_dataset ICFG-PEDES --dataset_name RSTPReid --root_dir "$DATA_ROOT" --ckpt "$CKPT_ICFG" --out "$XD_EMB_FULL/irra_icfg_on_rstp_full.pt"
```

**Bước 4C.2**: Train nhẹ `GalleryContext` (2.37M params) trên `train` của B và đánh giá trên `test` của B:
```bash
%%bash
XD_EMB_FULL="/kaggle/working/embeddings_xd_full"
OUT_DIR="/kaggle/working/es-cross-domain-4C"
BEST_LR="4e-5"

for TAG in cuhk_on_rstp icfg_on_rstp; do
  python train_embeddings.py \
    --name "xd4C_irra_${TAG}" \
    --embeddings_file "$XD_EMB_FULL/irra_${TAG}_full.pt" \
    --output_dir "$OUT_DIR" \
    --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
    --optimizer AdamW --lr "$BEST_LR" --lr_factor 5 --weight_decay 1e-3 \
    --candidate_topk 10 --memory_layers 1 \
    --rerank_alpha 0.2 --rerank_temperature 0.07 \
    --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
    --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
    --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
    --alpha_sweep_each_epoch
done
```

### 4.4. Cell Python tổng hợp kết quả Cross-Dataset (`4A / 4B / 4C`)
```python
import glob, os, re

for mode, folder in [("4A", "/kaggle/working/es-cross-domain-4A"), ("4B", "/kaggle/working/es-cross-domain-4B"), ("4C", "/kaggle/working/es-cross-domain-4C")]:
    logs = sorted(glob.glob(f"{folder}/*/*/train_log.txt"))
    if not logs:
        continue
    print(f"\n### Cross-Dataset {mode}")
    print("| Run | Base R@1 | Base mAP | Gal R@1 (α=0.2) | ΔR@1 | Gal mAP | ΔmAP | Sweep Best R@1 (α) | Sweep Best mAP (α) |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for log_path in logs:
        run_name = os.path.basename(os.path.dirname(log_path))
        txt = open(log_path).read()
        base_m = re.search(r"\|\s*t2i-base\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
        b_r1, b_map = (float(base_m.group(1)), float(base_m.group(2))) if base_m else (0.0, 0.0)
        gal_rows = re.findall(r"\|\s*t2i-gallery\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)", txt)
        g_r1 = max((float(r[0]) for r in gal_rows), default=0.0)
        g_map = max((float(r[1]) for r in gal_rows), default=0.0)
        am = re.search(
            r"Alpha sweep best .*?\| best R@1=([\d.]+) \(alpha=([\d.]+),.*?\| best mAP=([\d.]+) \(alpha=([\d.]+),",
            txt,
        )
        a_r1 = f"{float(am.group(1)):.3f} (`{am.group(2)}`)" if am else "—"
        a_map = f"{float(am.group(3)):.3f} (`{am.group(4)}`)" if am else "—"
        print(f"| `{run_name}` | {b_r1:.3f} | {b_map:.3f} | {g_r1:.3f} | {g_r1 - b_r1:+.3f} | {g_map:.3f} | {g_map - b_map:+.3f} | {a_r1} | {a_map} |")
```

---

## Phần 5: Tiện ích — Quét lại `rerank_alpha` độc lập (`--eval_only`) trên checkpoint có sẵn

Dùng khi bạn muốn quét lại $\alpha$ với bước nhảy mịn hơn (vd `--alpha_step 0.05`) hoặc quét trên bất kỳ `best.pth` nào mà không cần train lại:

```bash
!python train_embeddings.py \
  --name resweep_alpha \
  --embeddings_file /kaggle/working/embeddings/irra_rstpreid.pt \
  --ckpt /kaggle/working/es-multi-baseline-final/irra_RSTPReid/<RUN_DIR>/best.pth \
  --eval_only \
  --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
  --output_dir /kaggle/working/es-alpha-resweep
```
