# Tìm & Khảo sát `rerank_alpha` từ `0.0` đến `1.0` (Bước nhảy `0.1`)

`rerank_alpha` ($\alpha \in [0, 1]$) là hệ số trộn giữa điểm gốc của baseline và điểm ngữ cảnh của reranker:
$$s_{\text{adj}} = \alpha \cdot s_{\text{base}} + (1 - \alpha) \cdot s_{\text{ctx}}$$
- $\alpha = 0.0$: dùng 100% điểm reranker (`t2i-ctx`).
- $\alpha = 1.0$: dùng 100% điểm baseline gốc (`t2i-base`).

> **Vì sao không cần train lại 11 lần cho 11 mức $\alpha$?**
> Khi `--rerank_alpha` đặt ở giá trị cố định, hàm loss Listwise Cross-Entropy **tối ưu trực tiếp trên `ctx_scores`** và không phụ thuộc vào $\alpha$. Nhờ vậy:
> - Chỉ cần **1 lần chạy Transformer** để trích xuất `ctx_scores` rồi áp lần lượt 11 mức $\alpha \in \{0.0, 0.1, \dots, 1.0\}$ (chỉ mất **~2–5 giây**).
> - Nếu muốn kiểm tra cả **đỉnh từng epoch riêng cho từng $\alpha$**, bật thêm `--alpha_sweep_each_epoch` ngay trong 1 lần train duy nhất.
> - *Chuẩn học thuật cho KLTN*: Nếu muốn chọn $\alpha$ tối ưu cho từng baseline/dataset mà tránh rò rỉ tập test, hãy export file `.pt` với `--val_dataset val` để chọn $\alpha$ trên tập `val`, rồi đánh giá cuối trên `test`. Còn để vẽ đường cong độ nhạy (Sensitivity Curve theo $\alpha \in [0, 1]$), có thể quét trực tiếp trên checkpoint đã train.

---

## Phần 0: Setup trên Kaggle

```python
!git clone --depth 1 -b main https://github.com/lqb464/irra-gallery.git /kaggle/working/irra-gallery
%cd /kaggle/working/irra-gallery
!pip install -q ftfy regex prettytable easydict yacs pyyaml
```

---

## Cách 1 (Nhanh nhất — ~2 giây/baseline): Quét `α = 0.0 → 1.0` trên checkpoint `best.pth` đã train sẵn

Dùng khi bạn đã có các file `best.pth` từ Pha 2 trong [multi_baseline_configs.md](file:///home/lqb464/Desktop/irra/multi_baseline_configs.md) (tự động nhận diện `K`, `type_embed`, `rank_embed`, `transformer`, `in_proj` từ checkpoint):

```bash
!python train_embeddings.py \
  --name alpha_sweep_irra_rstp \
  --embeddings_file /kaggle/working/embeddings/irra_rstpreid.pt \
  --ckpt /kaggle/working/es-multi-baseline-final/irra_RSTPReid/<RUN_DIR>/best.pth \
  --eval_only \
  --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
  --output_dir /kaggle/working/es-alpha-sweep
```

*(Thay `embeddings_file` và `ckpt` bằng các baseline khác: `clip`, `rde`, `dm_adapter`, `itself`.)*

---

## Cách 2: Train 1 lần (`bs=256, 20 epoch`) + Quét luôn 11 mức `α` (`0.0 → 1.0`, bước `0.1`)

- `--alpha_sweep`: cuối quá trình train, tự động load `best.pth` và in bảng 11 mức $\alpha \in [0.0, 1.0]$.
- `--alpha_sweep_each_epoch`: *(tùy chọn)* ở mỗi epoch, quét ngầm cả 11 mức $\alpha$ và in bảng **Best R@1 / Best mAP riêng cho từng $\alpha$** khi kết thúc train.

```bash
!python train_embeddings.py \
  --name train_with_alpha_sweep \
  --embeddings_file /kaggle/working/embeddings/irra_rstpreid.pt \
  --output_dir /kaggle/working/es-alpha-sweep \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha 0.2 --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05 \
  --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
  --alpha_sweep_each_epoch
```

### Đối chiếu thêm với `--rerank_alpha train` (để mô hình tự học $\alpha$)
```bash
!python train_embeddings.py \
  --name alpha_learned_irra_rstp \
  --embeddings_file /kaggle/working/embeddings/irra_rstpreid.pt \
  --output_dir /kaggle/working/es-alpha-sweep \
  --batch_size 256 --num_epoch 20 --warmup_epochs 2 \
  --optimizer AdamW --lr 4e-5 --lr_factor 5 --weight_decay 1e-3 \
  --candidate_topk 10 --memory_layers 1 \
  --rerank_alpha train --rerank_temperature 0.07 \
  --rerank_dropout 0.3 --rank_embed_dropout 0.5 \
  --rerank_feat_noise 0.01 --rerank_label_smoothing 0.05
```

---

## Cách 3: Vòng lặp quét `α` cho toàn bộ 5 Baseline × 3 Dataset

Nếu bạn đã chạy xong Pha 2 trong thư mục `/kaggle/working/es-multi-baseline-final`, cell này sẽ tự động tìm `best.pth` mới nhất của từng cặp `(baseline, dataset)` và quét `α = 0.0..1.0 (step 0.1)` cho tất cả:

```bash
%%bash
EMB_DIR="/kaggle/working/embeddings"
CKPT_ROOT="/kaggle/working/es-multi-baseline-final"
OUT_DIR="/kaggle/working/es-alpha-sweep"

for BASELINE in irra clip rde dm_adapter itself; do
  for DS in rstpreid cuhkpedes icfgpedes; do
    EMB_PATH="$EMB_DIR/${BASELINE}_${DS}.pt"
    CKPT_PATH=$(ls -td "$CKPT_ROOT"/*/*"es_${BASELINE}_${DS}_"*/best.pth 2>/dev/null | head -n 1)
    if [ ! -f "$EMB_PATH" ] || [ -z "$CKPT_PATH" ]; then
      echo "[SKIP] $BASELINE on $DS (emb or best.pth missing)"
      continue
    fi
    echo "=== Alpha sweep: $BASELINE on $DS ==="
    python train_embeddings.py \
      --name "alpha_sweep_${BASELINE}_${DS}" \
      --embeddings_file "$EMB_PATH" \
      --ckpt "$CKPT_PATH" \
      --eval_only \
      --alpha_sweep --alpha_min 0.0 --alpha_max 1.0 --alpha_step 0.1 \
      --output_dir "$OUT_DIR"
  done
done
```

---

## Phần 4: Cell Python tự động tổng hợp `α` tối ưu từ toàn bộ log

```python
import glob, os, re

out_dir = "/kaggle/working/es-alpha-sweep"
logs = sorted(glob.glob(f"{out_dir}/*/*/train_log.txt"))

print("| Run | Best R@1 (α) | ΔR@1 | Best mAP (α) | ΔmAP |")
print("|---|---|---:|---|---:|")

for log_path in logs:
    run_name = os.path.basename(os.path.dirname(log_path))
    txt = open(log_path).read()
    m = re.search(
        r"Alpha sweep best .*?\| best R@1=([\d.]+) \(alpha=([\d.]+), dR1=([+\-\d.]+)\) \| "
        r"best mAP=([\d.]+) \(alpha=([\d.]+), dmAP=([+\-\d.]+)\)",
        txt,
    )
    if m:
        print(
            f"| `{run_name}` | {float(m.group(1)):.3f} (`α={m.group(2)}`) | {m.group(3)} | "
            f"{float(m.group(4)):.3f} (`α={m.group(5)}`) | {m.group(6)} |"
        )
```
