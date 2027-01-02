"""Train and evaluate HCR-Rerank (`CST` + `EBGR` + raw 66-point simplex sweep).

Runs exclusively:
  - Branch 1 (`old_gc` / `CST`): GalleryContext (a+b+c, ~2.37M, lr=4e-5 * 5 = 2e-4)
  - Branch 2 (`b2` / `EBGR`)   : HybridRelationalReranker (~594K, ce_mil, sem_lr=4e-5, sem_wd=2e-2)
  - Fusion (`ensemble_parallel`): pure `raw` score fusion sweeping all 66 simplex points
                                  (w_base + w_old + w_b2 = 1.0, step=0.1) on best_R1, best_mAP,
                                  and best_sweep checkpoint pairs.

Outputs clean sweep_11x11-style 66-row ASCII logs (`formatted_logs/*_hcr_log.txt`),
TopKExactRanker exact tail-invariant metrics, and Cross-Dataset checkpoint metadata.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from model.gallery_context import GalleryContext
from model.relational_reranker import (
    RelationalGraphReranker,
    build_relational_features,
    compute_qbnorm_stats,
    compute_reciprocal_gallery_graph,
    compute_relational_loss,
)
from solver.lr_scheduler import LRSchedulerWithWarmup
from engine.rerank_utils import (
    _lr_lambda,
    build_grid,
    build_split_relational_cache,
    compute_full_sim,
    make_eval_table,
    make_per_epoch_best_table,
    make_sweep_table,
    rank_fast,
    set_seed,
    setup_file_logger,
)
from utils.hcr_log_format import format_hcr_log_text
from utils.metrics import rank as reference_rank


class TopKExactRanker:
    """Exact tail-invariant CMC/mAP/mINP evaluator for Top-K reranking (~1ms even on ICFG-PEDES)."""

    @torch.no_grad()
    def __init__(
        self,
        base_sim: torch.Tensor,
        topk_ids: torch.Tensor,
        base_topk: torch.Tensor,
        outside_max: torch.Tensor,
        q_pids: torch.Tensor,
        g_pids: torch.Tensor,
        max_rank: int = 10,
        chunk_size: int = 1024,
    ) -> None:
        num_q, num_g = int(base_sim.shape[0]), int(base_sim.shape[1])
        k = int(topk_ids.shape[1])
        assert k >= 1, f"TopKExactRanker requires K ({k}) >= 1"

        self.dev = torch.device("cuda") if torch.cuda.is_available() else base_sim.device
        self.max_rank = int(max_rank)
        self.k = k

        q_pids_d = q_pids.to(device=self.dev)
        g_pids_d = g_pids.to(device=self.dev)
        topk_ids_d = topk_ids.to(device=self.dev)
        ranks_full = torch.arange(1, num_g + 1, dtype=torch.float32, device=self.dev).unsqueeze(0)
        pos_idx_full = torch.arange(num_g, dtype=torch.float32, device=self.dev).unsqueeze(0)
        ranks_tail = ranks_full[:, k:]
        tail_pos_idx = pos_idx_full[:, k:]

        num_rel = torch.empty(num_q, dtype=torch.float32, device=self.dev)
        ap_tail_num = torch.empty(num_q, dtype=torch.float32, device=self.dev)
        last_pos_tail = torch.empty(num_q, dtype=torch.float32, device=self.dev)
        m_tail_cmc = (
            torch.empty((num_q, self.max_rank - k), dtype=torch.float32, device=self.dev)
            if k < self.max_rank
            else None
        )
        cmc_sum = torch.zeros(self.max_rank, dtype=torch.float64, device=self.dev)
        ap_sum = 0.0
        inp_sum = 0.0

        head_offsets = torch.arange(k, 0, -1, dtype=torch.float32, device=self.dev).unsqueeze(0) * 1e-3
        for start in range(0, num_q, chunk_size):
            end = min(start + chunk_size, num_q)
            sim_c = base_sim[start:end].to(device=self.dev, dtype=torch.float32).clone()
            ids_c = topk_ids_d[start:end]
            # Strictly decreasing sentinels > row_max guarantee idx_c[:, :k] == ids_c in exact
            # slot order [0..k-1] even when top-K candidates have identical tied cosine scores.
            row_max = sim_c.amax(dim=1, keepdim=True)
            sim_c.scatter_(1, ids_c, row_max + 1.0 + head_offsets)

            idx_c = torch.argsort(sim_c, dim=1, descending=True, stable=True)
            m_f = g_pids_d[idx_c].eq(q_pids_d[start:end].unsqueeze(1)).float()
            if m_tail_cmc is not None:
                m_tail_cmc[start:end] = m_f[:, k : self.max_rank]
            nr_c = m_f.sum(dim=1).clamp(min=1.0)
            num_rel[start:end] = nr_c
            tmp_cmc = m_f.cumsum(dim=1)
            ap_tail_num[start:end] = ((tmp_cmc[:, k:] / ranks_tail) * m_f[:, k:]).sum(dim=1)
            last_pos_tail[start:end] = (m_f[:, k:] * tail_pos_idx).amax(dim=1)

            cmc_sum += m_f[:, : self.max_rank].cumsum(dim=1).clamp(max=1).to(torch.float64).sum(dim=0)
            ap_sum += float((((tmp_cmc / ranks_full) * m_f).sum(dim=1) / nr_c).sum().item())
            last_pos_c = (m_f * pos_idx_full).amax(dim=1)
            inp_sum += float((nr_c / (last_pos_c + 1.0)).sum().item())

        all_cmc = (cmc_sum / max(1, num_q)) * 100.0
        self.scattered_base_metrics = (
            float(all_cmc[0].item()),
            float(all_cmc[4].item()),
            float(all_cmc[9].item()),
            float(ap_sum / max(1, num_q) * 100.0),
            float(inp_sum / max(1, num_q) * 100.0),
        )
        self.num_rel = num_rel
        self.ap_tail_num = ap_tail_num
        self.last_pos_tail = last_pos_tail
        self.m_tail_cmc = m_tail_cmc
        self.base_topk_pos = g_pids_d[topk_ids_d].eq(q_pids_d.unsqueeze(1)).float()
        self.ranks_head = torch.arange(1, k + 1, dtype=torch.float32, device=self.dev).unsqueeze(0)
        self.head_pos_idx = torch.arange(k, dtype=torch.float32, device=self.dev).unsqueeze(0)

    @torch.no_grad()
    def eval_topk(
        self,
        scores: torch.Tensor,
        cand_pos_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, float]:
        pos = self.base_topk_pos if cand_pos_mask is None else cand_pos_mask.to(device=self.dev, dtype=torch.float32)
        order = torch.argsort(scores.to(device=self.dev, dtype=torch.float32), dim=1, descending=True, stable=True)
        m_head = pos.gather(1, order)

        m_cmc = torch.cat([m_head, self.m_tail_cmc], dim=1) if self.m_tail_cmc is not None else m_head[:, : self.max_rank]
        cmc = m_cmc.cumsum(dim=1).clamp(max=1).to(torch.float64).mean(dim=0) * 100.0
        ap_head_num = ((m_head.cumsum(dim=1) / self.ranks_head) * m_head).sum(dim=1)
        m_ap = float(((ap_head_num + self.ap_tail_num) / self.num_rel).mean().item() * 100.0)

        last_pos_head = (m_head * self.head_pos_idx).amax(dim=1)
        last_pos = torch.maximum(self.last_pos_tail, last_pos_head)
        m_inp = float((self.num_rel / (last_pos + 1.0)).mean().item() * 100.0)

        return (
            float(cmc[0].item()),
            float(cmc[4].item()),
            float(cmc[9].item()),
            m_ap,
            m_inp,
        )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_ckpt_payload(
    model: nn.Module,
    epoch: int,
    method: str,
    loss_mode: str,
    baseline: str,
    ds_name: str,
    config: Dict,
) -> Dict:
    return {
        "model": model.state_dict(),
        "epoch": epoch,
        "method": method,
        "loss_mode": loss_mode,
        "baseline": baseline,
        "dataset": ds_name,
        "config": config,
    }


def _strip_gc_state_dict(raw_obj: Dict) -> Dict[str, torch.Tensor]:
    raw_sd = raw_obj["model"] if isinstance(raw_obj, dict) and "model" in raw_obj else raw_obj
    out: Dict[str, torch.Tensor] = {}
    for kk, vv in raw_sd.items():
        name = kk[7:] if kk.startswith("module.") else kk
        if name.startswith("gallery_context."):
            name = name[len("gallery_context."):]
        out[name] = vv
    return out


def _resolve_external_old_gc_ckpts(ckpt_dir: str, baseline: str, ds_name: str) -> Tuple[Optional[Path], Optional[Path]]:
    if not ckpt_dir:
        return None, None
    root = Path(ckpt_dir)
    if not root.exists():
        return None, None
    patterns = [
        f"{baseline}_{ds_name}/old_gc/best_a02.pth",
        f"{baseline}_{ds_name}/*/best.pth",
        f"{baseline}_{ds_name}/best.pth",
    ]
    r1_ckpt = None
    for pat in patterns:
        hits = sorted(root.glob(pat))
        if hits:
            r1_ckpt = hits[0]
            break
    if r1_ckpt is None:
        # Case-insensitive fallback (e.g. rstpreid vs RSTPReid)
        for p in sorted(root.rglob("*.pth")):
            pl = str(p).lower()
            if f"{baseline.lower()}_{ds_name.lower()}" in pl and p.name in ("best_a02.pth", "best.pth"):
                r1_ckpt = p
                break
    map_ckpt = None
    if r1_ckpt is not None:
        cand = r1_ckpt.parent / "best_map.pth"
        if cand.is_file():
            map_ckpt = cand
    return r1_ckpt, map_ckpt


def build_old_gc(
    embed_dim: int,
    k: int,
    dropout: float = 0.3,
    rank_embed_dropout: float = 0.5,
    label_smoothing: float = 0.05,
    rerank_temperature: float = 0.07,
    rerank_alpha: float = 0.2,
    use_type_embed: bool = True,
    use_rank_embed: bool = True,
    use_transformer: bool = True,
) -> GalleryContext:
    return GalleryContext(
        embed_dim=embed_dim,
        candidate_topk=k,
        neighbor_k=0,
        memory_layers=1,
        rerank_alpha=rerank_alpha,
        rerank_temperature=rerank_temperature,
        dropout=dropout,
        use_rank_embed=use_rank_embed,
        rank_embed_dropout=rank_embed_dropout,
        label_smoothing=label_smoothing,
        use_type_embed=use_type_embed,
        use_transformer=use_transformer,
    )


def build_old_gc_optimizer(
    model: GalleryContext,
    gc_lr: float = 4e-5,
    gc_lr_factor: float = 5.0,
    gc_bias_lr_factor: float = 2.0,
    gc_weight_decay: float = 1e-3,
    num_epoch: int = 20,
    warmup_epochs: int = 2,
) -> Tuple[torch.optim.Optimizer, LRSchedulerWithWarmup]:
    """Match solver/build.py 1:1 where self.gallery_context gets lr * lr_factor (4e-5 * 5 = 2e-4)."""
    params = []
    for key, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if "bias" in key:
            params.append({
                "params": [value],
                "lr": gc_lr * gc_bias_lr_factor,
                "weight_decay": 0.0,
            })
        else:
            params.append({
                "params": [value],
                "lr": gc_lr * gc_lr_factor,
                "weight_decay": gc_weight_decay,
            })
    optimizer = torch.optim.AdamW(params, lr=gc_lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = LRSchedulerWithWarmup(
        optimizer,
        milestones=(20, 50),
        gamma=0.1,
        mode="cosine",
        warmup_factor=0.1,
        warmup_epochs=warmup_epochs,
        warmup_method="linear",
        total_epochs=num_epoch,
        target_lr=0.0,
        power=0.9,
    )
    return optimizer, scheduler


def build_rel_optimizer(
    model: RelationalGraphReranker,
    lr: float,
    weight_decay: float,
    sem_lr: float,
    sem_weight_decay: float,
    num_epoch: int,
    warmup_epochs: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    rel_params, sem_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith(("sem_q_proj.", "sem_c_proj.")):
            sem_params.append(param)
        else:
            rel_params.append(param)
    param_groups = [{"params": rel_params, "lr": lr, "weight_decay": weight_decay}]
    if sem_params:
        param_groups.append({"params": sem_params, "lr": sem_lr, "weight_decay": sem_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: _lr_lambda(e, warmup_epochs, num_epoch)
    )
    return optimizer, scheduler


def reconstruct_gallery(g_raw: torch.Tensor, v_ids: Optional[torch.Tensor]) -> torch.Tensor:
    if g_raw.ndim == 3 and v_ids is not None:
        return g_raw[v_ids, torch.arange(g_raw.shape[1])]
    return g_raw


def sample_view_gallery(
    g_raw: torch.Tensor,
    g_aux_raw: Optional[torch.Tensor],
    view_mode: str,
    epoch: int,
    max_views: int,
    seed: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], str]:
    has_aux = g_aux_raw is not None
    if g_raw.ndim == 3:
        total_views, num_imgs = int(g_raw.shape[0]), int(g_raw.shape[1])
        usable = min(total_views, max_views) if max_views > 0 else total_views
        if view_mode == "clean" or usable == 1:
            v_ids = torch.zeros(num_imgs, dtype=torch.int64)
            tag = "clean(0)"
        elif view_mode == "per_epoch":
            v = (epoch - 1) % usable
            v_ids = torch.full((num_imgs,), v, dtype=torch.int64)
            tag = f"per_epoch({v}/{usable})"
        elif view_mode == "per_image":
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed + epoch * 7919)
            v_ids = torch.randint(0, usable, (num_imgs,), generator=gen)
            tag = f"per_image(M={usable})"
        else:
            raise ValueError(f"Unsupported view_mode: {view_mode}")
        img_ids = torch.arange(num_imgs)
        sel_m = g_raw[v_ids, img_ids]
        sel_a = g_aux_raw[v_ids, img_ids] if has_aux else None
        return sel_m, sel_a, v_ids, tag
    return g_raw, g_aux_raw, None, "single"


@torch.no_grad()
def predict_old_gc_scores(
    model: GalleryContext,
    q_feats: torch.Tensor,
    g_feats: torch.Tensor,
    topk_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    measure_ms: bool = False,
) -> Tuple[torch.Tensor, float]:
    model.eval()
    num_q = int(topk_ids.shape[0])
    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    chunks = []
    k = int(topk_ids.shape[1])
    eff_bs = max(1, min(batch_size, 1_600_000 // max(1, k * k)))
    for start in range(0, num_q, eff_bs):
        end = min(start + eff_bs, num_q)
        qm = q_feats[start:end].to(device=device, dtype=torch.float32)
        ids = topk_ids[start:end].to(device=g_feats.device)
        cm = g_feats[ids].to(device=device, dtype=torch.float32)
        sc = model._contextual_scores_batch(qm, cm)
        chunks.append(sc.cpu().float())

    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, num_q)
    return torch.cat(chunks, dim=0), ms_per_q


@torch.no_grad()
def predict_rel_scores(
    model: RelationalGraphReranker,
    node_feats: torch.Tensor,
    edge_feats: torch.Tensor,
    base_topk: torch.Tensor,
    q_main: torch.Tensor,
    g_main: torch.Tensor,
    s_main_tk: torch.Tensor,
    topk_ids: torch.Tensor,
    device: torch.device,
    q_abs_ids: Optional[torch.Tensor] = None,
    batch_size: int = 256,
    measure_ms: bool = False,
) -> Tuple[torch.Tensor, float]:
    model.eval()
    need_sem = model.use_hybrid_semantic
    num_q = int(node_feats.shape[0])
    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    chunks = []
    k = int(topk_ids.shape[1])
    eff_bs = max(1, min(batch_size, 1_600_000 // max(1, k * k)))
    for start in range(0, num_q, eff_bs):
        end = min(start + eff_bs, num_q)
        nf_c = node_feats[start:end].to(device=device, dtype=torch.float32)
        ef_c = edge_feats[start:end].to(device=device, dtype=torch.float32)
        sb_c = base_topk[start:end].to(device=device, dtype=torch.float32)
        qm_c = cm_c = sm_c = None
        if need_sem:
            if q_abs_ids is not None:
                qm_c = q_main[q_abs_ids[start:end]].to(device=device, dtype=torch.float32)
            else:
                qm_c = q_main[start:end].to(device=device, dtype=torch.float32)
            cm_c = g_main[topk_ids[start:end].to(device=g_main.device)].to(device=device, dtype=torch.float32)
            sm_c = s_main_tk[start:end].to(device=device, dtype=torch.float32)
        sf_c, _ = model(nf_c, ef_c, sb_c, qm_c, cm_c, sm_c)
        chunks.append(sf_c.cpu().float())

    if measure_ms and device.type == "cuda":
        torch.cuda.synchronize()
    ms_per_q = (time.perf_counter() - t0) * 1000.0 / max(1, num_q)
    return torch.cat(chunks, dim=0), ms_per_q


@torch.no_grad()
def evaluate_topk_sweep(
    exact_ranker: TopKExactRanker,
    anchor_topk: torch.Tensor,
    rerank_topk: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    alphas: List[float],
    cand_pos_mask: Optional[torch.Tensor] = None,
) -> List[Dict]:
    """Evaluate alpha * anchor_topk + (1 - alpha) * rerank_topk via exact tail-invariant ranker."""
    anc_d = anchor_topk.to(device=exact_ranker.dev, dtype=torch.float32)
    rer_d = rerank_topk.to(device=exact_ranker.dev, dtype=torch.float32)

    sweep_rows: List[Dict] = []
    for a in alphas:
        adj = a * anc_d + (1.0 - a) * rer_d
        r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(adj, cand_pos_mask=cand_pos_mask)
        sweep_rows.append({
            "alpha": a,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })
    return sweep_rows


def row_for_alpha(sweep_rows: List[Dict], alpha: float) -> Dict:
    for r in sweep_rows:
        if abs(r["alpha"] - alpha) < 1e-6:
            return r
    raise KeyError(f"Alpha {alpha} not found in sweep_rows")


def _round_simplex_rows(rows: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for r in rows:
        out.append({
            "w_base": round(float(r["w_base"]), 4),
            "w_old": round(float(r["w_old"]), 4),
            "w_b2": round(float(r["w_b2"]), 4),
            "R1": round(float(r["R1"]), 4),
            "R5": round(float(r["R5"]), 4),
            "R10": round(float(r["R10"]), 4),
            "mAP": round(float(r["mAP"]), 4),
            "mINP": round(float(r["mINP"]), 4),
            "dR1": round(float(r["dR1"]), 4),
            "dR5": round(float(r["dR5"]), 4),
            "dmAP": round(float(r["dmAP"]), 4),
        })
    return out


def build_simplex_grid(step: float = 0.1) -> List[Tuple[float, float, float]]:
    n = int(round(1.0 / step))
    triples: List[Tuple[float, float, float]] = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            triples.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return triples


@torch.no_grad()
def evaluate_ensemble_scores(
    exact_ranker: TopKExactRanker,
    s_base: torch.Tensor,
    s_m1: torch.Tensor,
    s_m2: torch.Tensor,
    base_m: Tuple[float, float, float, float, float],
    params: int,
    ms_per_q: float,
    step: float = 0.1,
    cand_pos_mask: Optional[torch.Tensor] = None,
) -> Dict:
    """Sweep pure raw 2-model blend (w_base=0), fixed 50/50 & 0.2/0.4/0.4, and 66-point simplex."""
    sb_d = s_base.to(device=exact_ranker.dev, dtype=torch.float32)
    s1_d = s_m1.to(device=exact_ranker.dev, dtype=torch.float32)
    s2_d = s_m2.to(device=exact_ranker.dev, dtype=torch.float32)

    all_rows: List[Dict] = []
    for wb, w1, w2 in build_simplex_grid(step):
        adj = wb * sb_d + w1 * s1_d + w2 * s2_d
        r1, r5, r10, m_ap, m_inp = exact_ranker.eval_topk(adj, cand_pos_mask=cand_pos_mask)
        all_rows.append({
            "w_base": wb, "w_old": w1, "w_b2": w2,
            "R1": r1, "R5": r5, "R10": r10, "mAP": m_ap, "mINP": m_inp,
            "dR1": r1 - base_m[0],
            "dR5": r5 - base_m[1],
            "dmAP": m_ap - base_m[3],
        })

    pure_rows = [r for r in all_rows if abs(r["w_base"]) < 1e-6 and r["w_old"] > 0.0 and r["w_b2"] > 0.0]
    p_r1 = max(pure_rows, key=lambda r: (r["R1"], r["mAP"]))
    p_map = max(pure_rows, key=lambda r: (r["mAP"], r["R1"]))
    row_50_50 = next(r for r in pure_rows if abs(r["w_old"] - 0.5) < 1e-6)
    row_fixed_3way = next(
        r for r in all_rows
        if abs(r["w_base"] - 0.2) < 1e-6 and abs(r["w_old"] - 0.4) < 1e-6 and abs(r["w_b2"] - 0.4) < 1e-6
    )

    s_r1 = max(all_rows, key=lambda r: (r["R1"], r["mAP"]))
    s_map = max(all_rows, key=lambda r: (r["mAP"], r["R1"]))

    return {
        "fixed_3way": {
            "weights": [0.2, 0.4, 0.4],
            "R1": row_fixed_3way["R1"], "dR1": row_fixed_3way["dR1"],
            "R5_at_R1": row_fixed_3way["R5"], "dR5_at_R1": row_fixed_3way["dR5"],
            "R10": row_fixed_3way["R10"],
            "mAP": row_fixed_3way["mAP"], "dmAP": row_fixed_3way["dmAP"],
            "mINP": row_fixed_3way["mINP"],
        },
        "blend_50_50": {
            "R1": row_50_50["R1"], "dR1": row_50_50["dR1"],
            "R5_at_R1": row_50_50["R5"], "dR5_at_R1": row_50_50["dR5"],
            "R10": row_50_50["R10"],
            "mAP": row_50_50["mAP"], "dmAP": row_50_50["dmAP"],
            "mINP": row_50_50["mINP"],
        },
        "oracle_2m": {
            "R1": p_r1["R1"], "R1_ep": 0, "dR1": p_r1["dR1"],
            "R5_at_R1": p_r1["R5"], "dR5_at_R1": p_r1["dR5"],
            "mAP": p_map["mAP"], "mAP_ep": 0, "dmAP": p_map["dmAP"],
            "w_old_r1": p_r1["w_old"], "w_b2_r1": p_r1["w_b2"],
            "w_old_map": p_map["w_old"], "w_b2_map": p_map["w_b2"],
        },
        "oracle_3m": {
            "R1": s_r1["R1"], "R1_a": s_r1["w_base"], "R1_ep": 0,
            "dR1": s_r1["dR1"],
            "R5_at_R1": s_r1["R5"], "dR5_at_R1": s_r1["dR5"],
            "mAP": s_map["mAP"], "mAP_a": s_map["w_base"], "mAP_ep": 0,
            "dmAP": s_map["dmAP"],
            "w_r1": [s_r1["w_base"], s_r1["w_old"], s_r1["w_b2"]],
            "w_map": [s_map["w_base"], s_map["w_old"], s_map["w_b2"]],
        },
        "simplex_66": _round_simplex_rows(all_rows),
    }


def build_epoch_caches(
    train_split: Dict[str, torch.Tensor],
    aux_weight: float,
    k: int,
    args: argparse.Namespace,
    device: torch.device,
) -> List[Dict]:
    """Prebuild 20-epoch multi-view cache ONCE per `(baseline, dataset)` pair."""
    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0
    g_aux_raw = train_split.get("gallery_aux") if has_aux else None
    q_a_tr = train_split.get("query_aux") if has_aux else None
    q_p_tr = train_split["query_pids"].to(torch.int64)
    g_p_tr = train_split["gallery_pids"].to(torch.int64)
    est_edge_bytes = int(args.num_epoch) * int(q_m_tr.shape[0]) * k * k * 4 * 2
    lazy_rel = est_edge_bytes > 2_500_000_000

    ep_caches: List[Dict] = []
    t_start = time.perf_counter()
    for ep in range(1, args.num_epoch + 1):
        g_m_ep, g_a_ep, v_ids, view_tag = sample_view_gallery(
            g_raw, g_aux_raw, args.train_view_mode, ep, args.max_train_views, args.seed
        )
        if lazy_rel:
            tr_c = build_split_relational_cache(
                q_m_tr, g_m_ep, q_a_tr, g_a_ep, q_p_tr, g_p_tr,
                aux_weight, k, None, None, device,
                is_train=True, use_qbnorm_candidates=False, tau=args.temperature,
                compute_rel_feats=False,
            )
            ep_caches.append({
                "epoch": ep,
                "view_tag": view_tag,
                "v_ids": v_ids,
                "aux_weight": aux_weight,
                "node_feats": None,
                "edge_feats": None,
                "base_topk": tr_c["base_topk"],
                "s_main_tk": tr_c["s_main_tk"],
                "pos_mask": tr_c["pos_mask"],
                "topk_ids": tr_c["topk_ids"],
                "q_abs_ids": tr_c["q_abs_ids"],
            })
        else:
            qb_full = compute_qbnorm_stats(
                q_bank_main=q_m_tr, g_main=g_m_ep, device=device,
                q_bank_aux=q_a_tr, g_aux=g_a_ep,
                q_bank_pids=q_p_tr, g_pids=g_p_tr,
                aux_weight=aux_weight, qb_topk=args.qb_topk,
                exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + ep,
            )
            graph_ep = compute_reciprocal_gallery_graph(
                g_main=g_m_ep, device=device, g_aux=g_a_ep, aux_weight=aux_weight, k1=args.k_recip,
            )
            tr_c = build_split_relational_cache(
                q_m_tr, g_m_ep, q_a_tr, g_a_ep, q_p_tr, g_p_tr,
                aux_weight, k, qb_full, graph_ep, device,
                is_train=True, use_qbnorm_candidates=False, tau=args.temperature,
                compute_rel_feats=True, rel_half=True,
            )
            del qb_full, graph_ep
            ep_caches.append({
                "epoch": ep,
                "view_tag": view_tag,
                "v_ids": v_ids,
                "aux_weight": aux_weight,
                "node_feats": tr_c["node_feats"],
                "edge_feats": tr_c["edge_feats"],
                "base_topk": tr_c["base_topk"],
                "s_main_tk": tr_c["s_main_tk"],
                "pos_mask": tr_c["pos_mask"],
                "topk_ids": tr_c["topk_ids"],
                "q_abs_ids": tr_c["q_abs_ids"],
            })
        del tr_c

    elapsed = time.perf_counter() - t_start
    if lazy_rel:
        print(f"Built {len(ep_caches)} lightweight epoch caches in {elapsed:.1f}s (lazy_rel=True for K={k} to bound RAM)")
    else:
        print(f"Built {len(ep_caches)} multi-view epoch caches in {elapsed:.1f}s")
    return ep_caches


@torch.no_grad()
def _compute_epoch_rel_feats(
    train_split: Dict[str, torch.Tensor],
    ep_c: Dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """On-demand per-epoch QB-Norm + k-Reciprocal features for large K (avoids 20x K^2 RAM blowup)."""
    aux_weight = float(ep_c.get("aux_weight", 0.0))
    has_aux = "query_aux" in train_split and "gallery_aux" in train_split and aux_weight > 0.0
    g_m_ep = reconstruct_gallery(train_split["gallery_feats"], ep_c["v_ids"])
    g_a_ep = reconstruct_gallery(train_split["gallery_aux"], ep_c["v_ids"]) if has_aux else None
    q_m_tr = train_split["query_feats"]
    q_a_tr = train_split.get("query_aux") if has_aux else None
    q_p_tr = train_split["query_pids"].to(torch.int64)
    g_p_tr = train_split["gallery_pids"].to(torch.int64)
    ep = int(ep_c["epoch"])

    qb_ep = compute_qbnorm_stats(
        q_bank_main=q_m_tr, g_main=g_m_ep, device=device,
        q_bank_aux=q_a_tr, g_aux=g_a_ep,
        q_bank_pids=q_p_tr, g_pids=g_p_tr,
        aux_weight=aux_weight, qb_topk=args.qb_topk,
        exclude_same_pid=True, max_bank=args.max_qb_bank, seed=args.seed + ep,
    )
    graph_ep = compute_reciprocal_gallery_graph(
        g_main=g_m_ep, device=device, g_aux=g_a_ep, aux_weight=aux_weight, k1=args.k_recip,
    )
    gm_d = g_m_ep.to(device=device, dtype=torch.float32)
    ga_d = g_a_ep.to(device=device, dtype=torch.float32) if (has_aux and g_a_ep is not None) else None

    topk_ids = ep_c["topk_ids"]
    q_abs_ids = ep_c["q_abs_ids"]
    sb_all = ep_c["base_topk"]
    sm_all = ep_c["s_main_tk"]
    num_active = int(topk_ids.shape[0])
    nf_list, ef_list = [], []
    for start in range(0, num_active, 256):
        end = min(start + 256, num_active)
        c_ids = topk_ids[start:end].to(device=device)
        sb_tk = sb_all[start:end].to(device=device, dtype=torch.float32)
        sm_tk = sm_all[start:end].to(device=device, dtype=torch.float32)
        cm_tk = gm_d[c_ids]
        if has_aux and ga_d is not None and q_a_tr is not None:
            ca_tk = ga_d[c_ids]
            qa_c = q_a_tr[q_abs_ids[start:end]].to(device=device, dtype=torch.float32)
            sa_tk = (qa_c.unsqueeze(1) * ca_tk).sum(dim=-1)
        else:
            ca_tk = None
            sa_tk = None
        nf, ef = build_relational_features(sb_tk, sm_tk, sa_tk, cm_tk, ca_tk, c_ids, qb_ep, graph_ep, tau=args.temperature)
        nf_list.append(nf.cpu().half())
        ef_list.append(ef.cpu().half())

    del gm_d, ga_d, qb_ep, graph_ep
    return torch.cat(nf_list, dim=0), torch.cat(ef_list, dim=0)


def finalize_method_summary(
    method_name: str,
    baseline: str,
    ds_name: str,
    loss_mode: str,
    params: int,
    ms_per_q: float,
    base_m: Tuple[float, float, float, float, float],
    best_a0: Dict,
    per_alpha_best: Dict[float, Dict],
    best_sw_rows: List[Dict],
    alphas: List[float],
    logger,
    extra: Optional[Dict] = None,
) -> Dict:
    best_pe_a_r1 = max(alphas, key=lambda a: per_alpha_best[a]["r1"])
    best_pe_a_map = max(alphas, key=lambda a: per_alpha_best[a]["map"])
    st_r1 = per_alpha_best[best_pe_a_r1]
    st_map = per_alpha_best[best_pe_a_map]

    sw_r1 = max(best_sw_rows, key=lambda r: (r["R1"], r["mAP"]))
    sw_map = max(best_sw_rows, key=lambda r: (r["mAP"], r["R1"]))

    logger.info(
        f"Best summary ({method_name} | {baseline} on {ds_name}) | "
        f"a=0 Best R@1={best_a0['R1']:.3f} (ep {best_a0['R1_ep']}, R5@R1={best_a0['R5_at_R1']:.3f}) | "
        f"a=0 Best mAP={best_a0['mAP']:.3f} (ep {best_a0['mAP_ep']})"
    )
    logger.info(
        "Alpha sweep per-epoch best across all epochs:\n"
        + str(make_per_epoch_best_table(per_alpha_best, alphas, base_m))
    )
    pe_line = (
        f"Sweep per-ep ({method_name} | {baseline} on {ds_name}) | "
        f"R@1={st_r1['r1']:.3f} (a={best_pe_a_r1:.2f}, e{st_r1['r1_ep']}, dR1={st_r1['r1']-base_m[0]:+.3f}, "
        f"R5@R1={st_r1['r5_at_r1']:.3f}, dR5={st_r1['r5_at_r1']-base_m[1]:+.3f}) | "
        f"mAP={st_map['map']:.3f} (a={best_pe_a_map:.2f}, e{st_map['map_ep']}, dmAP={st_map['map']-base_m[3]:+.3f})"
    )
    logger.info(pe_line)
    print(f"  [{method_name}] {pe_line}")

    summary = {
        "method": method_name,
        "loss_mode": loss_mode,
        "params": params,
        "ms_per_q": ms_per_q,
        "rerank_a0": {
            "R1": best_a0["R1"], "R1_ep": best_a0["R1_ep"], "dR1": best_a0["R1"] - base_m[0],
            "R5_at_R1": best_a0["R5_at_R1"], "dR5_at_R1": best_a0["R5_at_R1"] - base_m[1],
            "mAP": best_a0["mAP"], "mAP_ep": best_a0["mAP_ep"], "dmAP": best_a0["mAP"] - base_m[3],
        },
        "sweep_best": {
            "R1": sw_r1["R1"], "R1_a": sw_r1["alpha"], "dR1": sw_r1["dR1"],
            "R5_at_R1": sw_r1["R5"], "dR5_at_R1": sw_r1["dR5"],
            "mAP": sw_map["mAP"], "mAP_a": sw_map["alpha"], "dmAP": sw_map["dmAP"],
        },
        "sweep_per_ep": {
            "R1": st_r1["r1"], "R1_a": best_pe_a_r1, "R1_ep": st_r1["r1_ep"],
            "dR1": st_r1["r1"] - base_m[0],
            "R5_at_R1": st_r1["r5_at_r1"], "dR5_at_R1": st_r1["r5_at_r1"] - base_m[1],
            "mAP": st_map["map"], "mAP_a": best_pe_a_map, "mAP_ep": st_map["map_ep"],
            "dmAP": st_map["map"] - base_m[3],
        },
    }
    if extra:
        summary.update(extra)
    return summary


def _torch_load_cpu_or_dev(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_external_old_gc(
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
    r1_ckpt: Path,
    map_ckpt: Optional[Path] = None,
    sweep_ckpt: Optional[Path] = None,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.old_gc")
    embed_dim = int(test_cache["q_main"].shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    ck_r1 = _torch_load_cpu_or_dev(r1_ckpt, device)
    cfg = ck_r1.get("config", {}) if isinstance(ck_r1, dict) and isinstance(ck_r1.get("config"), dict) else {}
    model_k = int(cfg.get("candidate_topk", k))
    model = build_old_gc(
        embed_dim=embed_dim,
        k=model_k,
        dropout=float(cfg.get("dropout", args.gc_dropout)),
        rank_embed_dropout=float(cfg.get("rank_embed_dropout", args.gc_rank_dropout)),
        label_smoothing=float(cfg.get("label_smoothing", args.label_smoothing)),
        rerank_temperature=float(cfg.get("rerank_temperature", args.temperature)),
        rerank_alpha=0.2,
        use_type_embed=bool(cfg.get("use_type_embed", True)),
        use_rank_embed=bool(cfg.get("use_rank_embed", True)),
        use_transformer=bool(cfg.get("use_transformer", True)),
    ).to(device)
    params = count_params(model)

    model.load_state_dict(_strip_gc_state_dict(ck_r1), strict=True)
    s_old_a02, ms_q = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device, measure_ms=True
    )
    sw_r1_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_a02, base_m, alphas)
    r0 = row_for_alpha(sw_r1_rows, 0.0)
    r02 = row_for_alpha(sw_r1_rows, 0.2)
    ep_r1 = int(ck_r1.get("epoch", 0)) if isinstance(ck_r1, dict) else 0

    if map_ckpt is not None and map_ckpt.is_file():
        ck_mp = _torch_load_cpu_or_dev(map_ckpt, device)
        model.load_state_dict(_strip_gc_state_dict(ck_mp), strict=True)
        s_old_map, _ = predict_old_gc_scores(
            model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
        )
        sw_mp_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_map, base_m, alphas)
        ep_mp = int(ck_mp.get("epoch", 0)) if isinstance(ck_mp, dict) else 0
    else:
        s_old_map = s_old_a02
        sw_mp_rows = sw_r1_rows
        ep_mp = ep_r1

    if sweep_ckpt is None:
        cand_sw = r1_ckpt.parent / "best_sweep.pth"
        sweep_ckpt = cand_sw if cand_sw.is_file() else None
    if sweep_ckpt is not None and sweep_ckpt.is_file():
        if sweep_ckpt.resolve() == r1_ckpt.resolve():
            s_old_sweep = s_old_a02
        else:
            ck_sw = _torch_load_cpu_or_dev(sweep_ckpt, device)
            model.load_state_dict(_strip_gc_state_dict(ck_sw), strict=True)
            s_old_sweep, _ = predict_old_gc_scores(
                model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
            )
    else:
        s_old_sweep = s_old_a02

    best_mp_row = max(sw_mp_rows, key=lambda r: (r["mAP"], r["R1"]))
    sw_r1_best = max(sw_r1_rows, key=lambda r: (r["R1"], r["mAP"]))
    print(
        f"\n--- [old_gc LOADED] {baseline}/{ds_name} from {r1_ckpt} | "
        f"a=0.2 R1={r02['R1']:.3f}({r02['dR1']:+.2f}) mAP={best_mp_row['mAP']:.3f}({best_mp_row['dmAP']:+.2f}) ---"
    )
    logger.info(f"Loaded external old_gc r1_ckpt={r1_ckpt} map_ckpt={map_ckpt}\n" + str(make_sweep_table(sw_r1_rows)))

    summary = {
        "method": "old_gc",
        "loss_mode": "ce",
        "loaded_from": str(r1_ckpt),
        "params": params,
        "ms_per_q": ms_q,
        "rerank_a0": {
            "R1": r0["R1"], "R1_ep": ep_r1, "dR1": r0["dR1"],
            "R5_at_R1": r0["R5"], "dR5_at_R1": r0["R5"] - base_m[1],
            "mAP": r0["mAP"], "mAP_ep": ep_r1, "dmAP": r0["dmAP"],
        },
        "gal_a02": {
            "R1": r02["R1"], "R1_ep": ep_r1, "dR1": r02["dR1"],
            "R5_at_R1": r02["R5"], "dR5_at_R1": r02["R5"] - base_m[1],
            "mAP": r02["mAP"], "mAP_ep": ep_r1, "dmAP": r02["dmAP"],
        },
        "sweep_best": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "dmAP": best_mp_row["dmAP"],
        },
        "sweep_per_ep": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "R1_ep": ep_r1,
            "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "mAP_ep": ep_mp,
            "dmAP": best_mp_row["dmAP"],
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_old_a02, s_old_map, s_old_sweep, params, ms_q


def load_external_rel_model(
    method_name: str,
    loss_mode: str,
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
    r1_ckpt: Path,
    map_ckpt: Optional[Path] = None,
    sweep_ckpt: Optional[Path] = None,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Load pretrained EBGR/B2 checkpoint for cross-dataset eval_only inference."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{method_name}.{loss_mode}")
    sem_dim = int(test_cache["q_main"].shape[1])
    base_m = test_cache["base_metrics"]

    ck_r1 = _torch_load_cpu_or_dev(r1_ckpt, device)
    cfg = ck_r1.get("config", {}) if isinstance(ck_r1, dict) and isinstance(ck_r1.get("config"), dict) else {}
    raw_sd = ck_r1["model"] if isinstance(ck_r1, dict) and "model" in ck_r1 else ck_r1
    model = RelationalGraphReranker(
        node_dim=int(cfg.get("node_dim", 12)),
        edge_dim=int(cfg.get("edge_dim", 4)),
        d_model=int(cfg.get("d_model", args.d_model)),
        nhead=int(cfg.get("nhead", args.nhead)),
        num_layers=int(cfg.get("num_layers", args.num_layers)),
        dropout=float(cfg.get("dropout", args.dropout)),
        res_scale=float(cfg.get("res_scale", args.res_scale)),
        use_hybrid_semantic=bool(cfg.get("use_hybrid_semantic", True)),
        sem_dim=int(cfg.get("sem_dim", sem_dim)),
        sem_dropout=float(cfg.get("sem_dropout", args.sem_dropout)),
    ).to(device)
    params = count_params(model)
    model.load_state_dict(raw_sd, strict=True)

    s_b2_a0, ms_q = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device, measure_ms=True,
    )
    sw_r1_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_b2_a0, base_m, alphas)
    r0 = row_for_alpha(sw_r1_rows, 0.0)
    ep_r1 = int(ck_r1.get("epoch", 0)) if isinstance(ck_r1, dict) else 0

    if map_ckpt is not None and map_ckpt.is_file():
        ck_mp = _torch_load_cpu_or_dev(map_ckpt, device)
        mp_sd = ck_mp["model"] if isinstance(ck_mp, dict) and "model" in ck_mp else ck_mp
        model.load_state_dict(mp_sd, strict=True)
        s_b2_map, _ = predict_rel_scores(
            model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
            test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
            device,
        )
        sw_mp_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_b2_map, base_m, alphas)
        ep_mp = int(ck_mp.get("epoch", 0)) if isinstance(ck_mp, dict) else 0
    else:
        s_b2_map = s_b2_a0
        sw_mp_rows = sw_r1_rows
        ep_mp = ep_r1

    if sweep_ckpt is None:
        cand_sw = r1_ckpt.parent / "best_sweep.pth"
        sweep_ckpt = cand_sw if cand_sw.is_file() else None
    if sweep_ckpt is not None and sweep_ckpt.is_file():
        if sweep_ckpt.resolve() == r1_ckpt.resolve():
            s_b2_sw = s_b2_a0
        else:
            ck_sw = _torch_load_cpu_or_dev(sweep_ckpt, device)
            sw_sd = ck_sw["model"] if isinstance(ck_sw, dict) and "model" in ck_sw else ck_sw
            model.load_state_dict(sw_sd, strict=True)
            s_b2_sw, _ = predict_rel_scores(
                model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
                test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
                device,
            )
    else:
        s_b2_sw = s_b2_a0

    sw_r1_best = max(sw_r1_rows, key=lambda r: (r["R1"], r["mAP"]))
    best_mp_row = max(sw_mp_rows, key=lambda r: (r["mAP"], r["R1"]))
    print(
        f"\n--- [{method_name}/{loss_mode} LOADED] {baseline}/{ds_name} from {r1_ckpt} | "
        f"a=0.0 R1={r0['R1']:.3f}({r0['dR1']:+.2f}) mAP={best_mp_row['mAP']:.3f}({best_mp_row['dmAP']:+.2f}) ---"
    )
    logger.info(f"Loaded external {method_name} r1_ckpt={r1_ckpt} map_ckpt={map_ckpt}\n" + str(make_sweep_table(sw_r1_rows)))

    summary = {
        "method": method_name,
        "loss_mode": loss_mode,
        "loaded_from": str(r1_ckpt),
        "params": params,
        "ms_per_q": ms_q,
        "rerank_a0": {
            "R1": r0["R1"], "R1_ep": ep_r1, "dR1": r0["dR1"],
            "R5_at_R1": r0["R5"], "dR5_at_R1": r0["R5"] - base_m[1],
            "mAP": r0["mAP"], "mAP_ep": ep_r1, "dmAP": r0["dmAP"],
        },
        "sweep_best": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "dmAP": best_mp_row["dmAP"],
        },
        "sweep_per_ep": {
            "R1": sw_r1_best["R1"], "R1_a": sw_r1_best["alpha"], "R1_ep": ep_r1,
            "dR1": sw_r1_best["dR1"],
            "R5_at_R1": sw_r1_best["R5"], "dR5_at_R1": sw_r1_best["dR5"],
            "mAP": best_mp_row["mAP"], "mAP_a": best_mp_row["alpha"], "mAP_ep": ep_mp,
            "dmAP": best_mp_row["dmAP"],
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_b2_a0, s_b2_map, s_b2_sw, params, ms_q


def train_old_gc_full(
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
    use_type_embed: bool = True,
    use_rank_embed: bool = True,
    use_transformer: bool = True,
    run_tag: str = "old_gc",
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Train GalleryContext (default full CST: a=Type + b=Rank + c=Transformer); saves best_a02, best_a0, best_map, best_sweep."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{run_tag}")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    embed_dim = int(q_m_tr.shape[1])
    k = int(test_cache["topk_ids"].shape[1])
    base_m = test_cache["base_metrics"]

    gc_cfg = {
        "embed_dim": embed_dim, "candidate_topk": k, "memory_layers": 1,
        "dropout": args.gc_dropout, "rank_embed_dropout": args.gc_rank_dropout,
        "label_smoothing": args.label_smoothing, "rerank_temperature": args.temperature,
        "use_type_embed": use_type_embed, "use_rank_embed": use_rank_embed, "use_transformer": use_transformer,
    }
    model = build_old_gc(
        embed_dim=embed_dim, k=k,
        dropout=args.gc_dropout, rank_embed_dropout=args.gc_rank_dropout,
        label_smoothing=args.label_smoothing, rerank_temperature=args.temperature,
        rerank_alpha=0.2,
        use_type_embed=use_type_embed,
        use_rank_embed=use_rank_embed,
        use_transformer=use_transformer,
    ).to(device)
    params = count_params(model)
    optimizer, scheduler = build_old_gc_optimizer(
        model, gc_lr=args.gc_lr, gc_lr_factor=args.gc_lr_factor,
        gc_bias_lr_factor=args.gc_bias_lr_factor, gc_weight_decay=args.gc_weight_decay,
        num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
    )
    print(f"\n--- [{run_tag}] {baseline}/{ds_name} | params={params:,} | lr={args.gc_lr*args.gc_lr_factor:.1e} ---")
    logger.info(
        f"{run_tag} params={params:,} type={use_type_embed} rank={use_rank_embed} "
        f"trans={use_transformer} lr={args.gc_lr}*{args.gc_lr_factor} wd={args.gc_weight_decay} K={k}"
    )

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_a02 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    best_sw_map = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []

    for ep_c in ep_caches:
        ep = ep_c["epoch"]
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        num_active = int(ep_c["q_abs_ids"].shape[0])
        gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen)

        model.train()
        loss_sum = acc_sum = cnt = 0.0
        for start in range(0, num_active, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs = int(idx.numel())
            q_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
            c_b = g_ep[ep_c["topk_ids"][idx]].to(device=device, dtype=torch.float32)
            sb_b = ep_c["base_topk"][idx].to(device=device, dtype=torch.float32)
            pm_b = ep_c["pos_mask"][idx].to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            ret = model.training_losses_from_candidates(q_b, c_b, sb_b, pm_b)
            loss = ret["rank"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += float(loss.detach().item()) * bs
            acc_sum += float(ret["ctx_acc"].detach().item()) * bs
            cnt += bs
        scheduler.step()
        if is_lazy:
            del nf_ep, ef_ep
            gc.collect()

        s_ctx_te, ms_q = predict_old_gc_scores(
            model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device, measure_ms=True
        )
        ms_list.append(ms_q)
        sw_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_ctx_te, base_m, alphas)
        r0 = row_for_alpha(sw_rows, 0.0)
        r02 = row_for_alpha(sw_rows, 0.2)
        r05 = row_for_alpha(sw_rows, 0.5)
        logger.info(
            f"Ep {ep:02d}/{args.num_epoch} ({ep_c['view_tag']}) | loss={loss_sum/cnt:.4f} acc={acc_sum/cnt:.4f} ms/q={ms_q:.3f}\n"
            + str(make_eval_table(
                base_m,
                (r0["R1"], r0["R5"], r0["R10"], r0["mAP"], r0["mINP"]),
                (r05["R1"], r05["R5"], r05["R10"], r05["mAP"], r05["mINP"]),
            ))
            + "\n" + str(make_sweep_table(sw_rows))
        )
        for row in sw_rows:
            st = per_alpha_best[row["alpha"]]
            if row["R1"] > st["r1"]:
                st["r1"] = row["R1"]; st["r1_ep"] = ep; st["r5_at_r1"] = row["R5"]
            if row["mAP"] > st["map"]:
                st["map"] = row["mAP"]; st["map_ep"] = ep

        if r0["R1"] > best_a0["R1"]:
            best_a0["R1"] = r0["R1"]; best_a0["R1_ep"] = ep; best_a0["R5_at_R1"] = r0["R5"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_a0.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        if r02["R1"] > best_a02["R1"]:
            best_a02["R1"] = r02["R1"]; best_a02["R1_ep"] = ep; best_a02["R5_at_R1"] = r02["R5"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_a02.pth")
        if r02["mAP"] > best_a02["mAP"]:
            best_a02["mAP"] = r02["mAP"]; best_a02["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_sweep.pth")
        ep_map_best = max(sw_rows, key=lambda r: (r["mAP"], r["R1"]))
        if ep_map_best["mAP"] > best_sw_map:
            best_sw_map = ep_map_best["mAP"]
            torch.save(make_ckpt_payload(model, ep, "old_gc", "ce", baseline, ds_name, gc_cfg), run_dir / "best_map.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} | a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) "
            f"| a=0.2: R1={r02['R1']:.3f}({r02['dR1']:+.2f}) mAP={ep_map_best['mAP']:.3f} "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f})"
        )

    # Extract cached test predictions from best_a02, best_map, and best_sweep
    ck_a02 = torch.load(run_dir / "best_a02.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_a02["model"], strict=True)
    s_old_test_a02, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )
    sw_best_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_old_test_a02, base_m, alphas)

    ck_mp = torch.load(run_dir / "best_map.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_mp["model"], strict=True)
    s_old_test_map, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )

    ck_sw = torch.load(run_dir / "best_sweep.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_sw["model"], strict=True)
    s_old_test_sweep, _ = predict_old_gc_scores(
        model, test_cache["q_main"], test_cache["g_main"], test_cache["topk_ids"], device
    )

    avg_ms = sum(ms_list) / max(1, len(ms_list))
    extra = {
        "gal_a02": {
            "R1": best_a02["R1"], "R1_ep": best_a02["R1_ep"], "dR1": best_a02["R1"] - base_m[0],
            "R5_at_R1": best_a02["R5_at_R1"], "dR5_at_R1": best_a02["R5_at_R1"] - base_m[1],
            "mAP": best_a02["mAP"], "mAP_ep": best_a02["mAP_ep"], "dmAP": best_a02["mAP"] - base_m[3],
        }
    }
    summary = finalize_method_summary(
        "old_gc", baseline, ds_name, "ce", params, avg_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger, extra=extra,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, params, avg_ms


def train_rel_model(
    method_name: str,
    loss_mode: str,
    args: argparse.Namespace,
    baseline: str,
    ds_name: str,
    run_dir: Path,
    train_split: Dict,
    ep_caches: List[Dict],
    test_cache: Dict,
    exact_ranker: TopKExactRanker,
    alphas: List[float],
    device: torch.device,
) -> Tuple[Dict, torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Train B2 (EBGR) HybridRelationalReranker; saves best.pth, best_map.pth, best_sweep.pth."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_file_logger(run_dir / "train_log.txt", f"{baseline.upper()}.{method_name}.{loss_mode}")
    set_seed(args.seed)

    g_raw = train_split["gallery_feats"]
    q_m_tr = train_split["query_feats"]
    sem_dim = int(q_m_tr.shape[1])
    base_m = test_cache["base_metrics"]

    rel_cfg = {
        "node_dim": 12, "edge_dim": 4, "d_model": args.d_model, "nhead": args.nhead,
        "num_layers": args.num_layers, "dropout": args.dropout, "res_scale": args.res_scale,
        "use_hybrid_semantic": True, "sem_dim": sem_dim, "sem_dropout": args.sem_dropout,
        "k_recip": args.k_recip, "qb_topk": args.qb_topk, "candidate_topk": int(test_cache["topk_ids"].shape[1]),
    }
    model = RelationalGraphReranker(
        node_dim=12, edge_dim=4,
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers,
        dropout=args.dropout, res_scale=args.res_scale,
        use_hybrid_semantic=True, sem_dim=sem_dim, sem_dropout=args.sem_dropout,
    ).to(device)
    own_params = count_params(model)
    optimizer, scheduler = build_rel_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay,
        sem_lr=args.sem_lr, sem_weight_decay=args.sem_weight_decay,
        num_epoch=args.num_epoch, warmup_epochs=args.warmup_epochs,
    )

    print(f"\n--- [{method_name}/{loss_mode}] {baseline}/{ds_name} | params={own_params:,} ---")
    logger.info(
        f"{method_name} loss={loss_mode} params={own_params:,} "
        f"sem_lr={args.sem_lr} sem_wd={args.sem_weight_decay}"
    )

    # Zero-init sanity check: epoch 0 must match exact Base top-K ordering
    exact_base_r1 = exact_ranker.eval_topk(test_cache["base_topk"])[0]
    s_ep0, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device,
    )
    ep0_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_ep0, base_m, [0.0])
    ep0_exact_diff = ep0_rows[0]["R1"] - exact_base_r1
    assert abs(ep0_exact_diff) < 1e-2, f"Zero-init check failed for {method_name}: diff_vs_exact_base={ep0_exact_diff}"
    print(f"  Ep 00 (zero-init check): R1={ep0_rows[0]['R1']:.3f} (diff_vs_exact_base={ep0_exact_diff:+.4f})")
    logger.info(f"Epoch 00 zero-init check: R1={ep0_rows[0]['R1']:.3f} diff_vs_exact_base={ep0_exact_diff:+.4f}")

    best_a0 = {"R1": -1.0, "R1_ep": 0, "R5_at_R1": 0.0, "mAP": -1.0, "mAP_ep": 0}
    best_sw_r1 = -1.0
    best_sw_map = -1.0
    per_alpha_best = {a: {"r1": -1.0, "r1_ep": 0, "r5_at_r1": 0.0, "map": -1.0, "map_ep": 0} for a in alphas}
    ms_list: List[float] = []

    for ep_c in ep_caches:
        ep = ep_c["epoch"]
        g_ep = reconstruct_gallery(g_raw, ep_c["v_ids"])
        num_active = int(ep_c["q_abs_ids"].shape[0])
        gen = torch.Generator(device="cpu").manual_seed(ep * 10007 + 42)
        perm = torch.randperm(num_active, generator=gen)

        if ep_c["node_feats"] is not None:
            nf_ep, ef_ep, is_lazy = ep_c["node_feats"], ep_c["edge_feats"], False
        else:
            nf_ep, ef_ep = _compute_epoch_rel_feats(train_split, ep_c, args, device)
            is_lazy = True

        model.train()
        loss_sum = acc_sum = delta_abs_sum = cnt = 0.0
        for start in range(0, num_active, args.batch_size):
            idx = perm[start : start + args.batch_size]
            bs = int(idx.numel())
            nf_b = nf_ep[idx].to(device=device, dtype=torch.float32)
            ef_b = ef_ep[idx].to(device=device, dtype=torch.float32)
            sb_b = ep_c["base_topk"][idx].to(device=device, dtype=torch.float32)
            pm_b = ep_c["pos_mask"][idx].to(device=device, dtype=torch.float32)
            qm_b = q_m_tr[ep_c["q_abs_ids"][idx]].to(device=device, dtype=torch.float32)
            cm_b = g_ep[ep_c["topk_ids"][idx]].to(device=device, dtype=torch.float32)
            sm_b = ep_c["s_main_tk"][idx].to(device=device, dtype=torch.float32)

            optimizer.zero_grad()
            s_final, delta_s = model(nf_b, ef_b, sb_b, qm_b, cm_b, sm_b)
            loss, acc = compute_relational_loss(
                s_final, delta_s, pm_b, loss_mode=loss_mode,
                temperature=args.temperature, label_smoothing=args.label_smoothing,
                reg_weight=args.reg_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_sum += float(loss.detach().item()) * bs
            acc_sum += float(acc.detach().item()) * bs
            delta_abs_sum += float(delta_s.detach().abs().mean().item()) * bs
            cnt += bs
        scheduler.step()
        if is_lazy:
            del nf_ep, ef_ep
            gc.collect()

        s_te, ms_q = predict_rel_scores(
            model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
            test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
            device, measure_ms=True,
        )
        ms_list.append(ms_q)
        sw_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_te, base_m, alphas)
        r0 = row_for_alpha(sw_rows, 0.0)
        r05 = row_for_alpha(sw_rows, 0.5)
        logger.info(
            f"Ep {ep:02d}/{args.num_epoch} ({ep_c['view_tag']}) | loss={loss_sum/cnt:.4f} "
            f"acc={acc_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} ms/q={ms_q:.3f}\n"
            + str(make_eval_table(
                base_m,
                (r0["R1"], r0["R5"], r0["R10"], r0["mAP"], r0["mINP"]),
                (r05["R1"], r05["R5"], r05["R10"], r05["mAP"], r05["mINP"]),
            ))
            + "\n" + str(make_sweep_table(sw_rows))
        )
        for row in sw_rows:
            st = per_alpha_best[row["alpha"]]
            if row["R1"] > st["r1"]:
                st["r1"] = row["R1"]; st["r1_ep"] = ep; st["r5_at_r1"] = row["R5"]
            if row["mAP"] > st["map"]:
                st["map"] = row["mAP"]; st["map_ep"] = ep

        if r0["R1"] > best_a0["R1"]:
            best_a0["R1"] = r0["R1"]; best_a0["R1_ep"] = ep; best_a0["R5_at_R1"] = r0["R5"]
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best.pth")
        if r0["mAP"] > best_a0["mAP"]:
            best_a0["mAP"] = r0["mAP"]; best_a0["mAP_ep"] = ep

        ep_sw_best = max(sw_rows, key=lambda r: (r["R1"], r["mAP"]))
        if ep_sw_best["R1"] > best_sw_r1:
            best_sw_r1 = ep_sw_best["R1"]
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best_sweep.pth")
        ep_map_best = max(sw_rows, key=lambda r: (r["mAP"], r["R1"]))
        if ep_map_best["mAP"] > best_sw_map:
            best_sw_map = ep_map_best["mAP"]
            torch.save(make_ckpt_payload(model, ep, method_name, loss_mode, baseline, ds_name, rel_cfg), run_dir / "best_map.pth")

        print(
            f"  Ep {ep:02d} | loss={loss_sum/cnt:.4f} |d|={delta_abs_sum/cnt:.4f} "
            f"| a=0: R1={r0['R1']:.3f}({r0['dR1']:+.2f}) R5={r0['R5']:.3f}({r0['dR5']:+.2f}) mAP={r0['mAP']:.3f}({r0['dmAP']:+.2f}) "
            f"| sw: R1={ep_sw_best['R1']:.3f}(a={ep_sw_best['alpha']:.1f}) mAP={ep_map_best['mAP']:.3f}"
        )

    ck = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    s_best_a0, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device,
    )
    sw_best_rows = evaluate_topk_sweep(exact_ranker, test_cache["base_topk"], s_best_a0, base_m, alphas)

    ck_mp = torch.load(run_dir / "best_map.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_mp["model"], strict=True)
    s_best_map, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device,
    )

    ck_sw = torch.load(run_dir / "best_sweep.pth", map_location=device, weights_only=False)
    model.load_state_dict(ck_sw["model"], strict=True)
    s_best_sw, _ = predict_rel_scores(
        model, test_cache["node_feats"], test_cache["edge_feats"], test_cache["base_topk"],
        test_cache["q_main"], test_cache["g_main"], test_cache["s_main_tk"], test_cache["topk_ids"],
        device,
    )

    own_ms = sum(ms_list) / max(1, len(ms_list))
    summary = finalize_method_summary(
        method_name, baseline, ds_name, loss_mode, own_params, own_ms,
        base_m, best_a0, per_alpha_best, sw_best_rows, alphas, logger,
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, s_best_a0, s_best_map, s_best_sw, own_params, own_ms


def parse_args(argv: Optional[List[str]] = None, prog: Optional[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Train and evaluate HCR-Rerank (CST + EBGR + raw 66-pt sweep).",
    )
    p.add_argument("--embeddings_file", required=True)
    p.add_argument("--output_dir", default="/kaggle/working/exp-hcr-5x3")
    p.add_argument("--run_name", default="", help="Optional output subdir name (default: {baseline}_{ds_tag}).")
    p.add_argument("--losses", nargs="+", default=["ce_mil"], choices=["ce", "ce_mil"])
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--old_gc_ckpt_dir", default="")
    p.add_argument("--eval_only", action="store_true", help="Skip training and evaluate pretrained --old_gc_ckpt + --b2_ckpt.")
    p.add_argument("--old_gc_ckpt", default="", help="Pretrained CST checkpoint (.pth) for --eval_only.")
    p.add_argument("--b2_ckpt", default="", help="Pretrained EBGR checkpoint (.pth) for --eval_only.")
    p.add_argument("--qb_bank_file", default="", help="Optional .pt bundle providing train query bank for QB-Norm when --embeddings_file is --test_only.")
    p.add_argument("--seed", type=int, default=1)

    p.add_argument("--candidate_topk", type=int, default=10)
    p.add_argument("--k_recip", type=int, default=20)
    p.add_argument("--qb_topk", type=int, default=50)
    p.add_argument("--max_qb_bank", type=int, default=8192)

    p.add_argument("--d_model", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--res_scale", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--reg_weight", type=float, default=0.05)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--sem_lr", type=float, default=4e-5)
    p.add_argument("--sem_weight_decay", type=float, default=2e-2)
    p.add_argument("--sem_dropout", type=float, default=0.3)

    p.add_argument("--gc_lr", type=float, default=4e-5)
    p.add_argument("--gc_lr_factor", type=float, default=5.0)
    p.add_argument("--gc_bias_lr_factor", type=float, default=2.0)
    p.add_argument("--gc_weight_decay", type=float, default=1e-3)
    p.add_argument("--gc_dropout", type=float, default=0.3)
    p.add_argument("--gc_rank_dropout", type=float, default=0.5)

    p.add_argument("--num_epoch", type=int, default=20)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--train_view_mode", default="per_image", choices=["per_image", "per_epoch", "clean"])
    p.add_argument("--max_train_views", type=int, default=5)
    return p.parse_args(argv)


def _already_done(summary_path: Path, losses: List[str]) -> bool:
    if not summary_path.is_file():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if "old_gc" not in data:
        return False
    per_loss = data.get("losses", {})
    for lm in losses:
        if lm not in per_loss:
            return False
        if "b2" not in per_loss[lm] or "ensemble_parallel" not in per_loss[lm]:
            return False
        ens = per_loss[lm]["ensemble_parallel"]
        if "r1_pair" not in ens or "map_pair" not in ens:
            return False
    return True


def run_hcr(argv: Optional[List[str]] = None, prog: Optional[str] = None) -> None:
    args = parse_args(argv, prog=prog)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle = _torch_load_cpu_or_dev(Path(args.embeddings_file), "cpu")

    baseline = str(bundle.get("baseline", "unknown"))
    ds_name = str(bundle.get("dataset_name", "unknown"))
    source_dataset = str(bundle.get("source_dataset", ds_name))
    ds_tag = ds_name if source_dataset == ds_name else f"{source_dataset}_to_{ds_name}"
    run_key = args.run_name.strip() if args.run_name.strip() else f"{baseline}_{ds_tag}"
    group_dir = Path(args.output_dir) / run_key
    summary_path = group_dir / "combo_summary.json"
    if args.skip_existing and _already_done(summary_path, args.losses):
        print(f"[SKIP] {summary_path} already covers HCR-Rerank losses={args.losses}")
        return

    aux_weight = float(bundle.get("aux_weight", 0.0))
    train_split = bundle.get("train")
    test_split = bundle["test"]
    has_aux = "query_aux" in test_split and "gallery_aux" in test_split and aux_weight > 0.0

    if not args.eval_only and train_split is None:
        raise ValueError("Training mode requires a bundle containing a 'train' split (use --eval_only for --test_only bundles).")

    if args.eval_only:
        if not args.old_gc_ckpt or not Path(args.old_gc_ckpt).is_file():
            raise FileNotFoundError(f"--eval_only requires valid --old_gc_ckpt, got: {args.old_gc_ckpt!r}")
        if not args.b2_ckpt or not Path(args.b2_ckpt).is_file():
            raise FileNotFoundError(f"--eval_only requires valid --b2_ckpt, got: {args.b2_ckpt!r}")

    group_dir.mkdir(parents=True, exist_ok=True)
    alphas = build_grid(0.0, 1.0, 0.1)
    k = min(args.candidate_topk, int(test_split["gallery_feats"].shape[0]))

    mode_tag = "EVAL-ONLY" if args.eval_only else "TRAIN+EVAL"
    print("\n====================================================================")
    print(f"Running HCR-Rerank [{mode_tag}] | {baseline} on {ds_tag} (losses={args.losses})")
    print("====================================================================")

    # Prepare TEST cache & exact tail-invariant ranker ONCE (frees 1.58GB base_sim on ICFG-PEDES)
    q_m_te = test_split["query_feats"]
    g_m_te = test_split["gallery_feats"]
    q_a_te = test_split.get("query_aux") if has_aux else None
    g_a_te = test_split.get("gallery_aux") if has_aux else None
    q_pids_te = test_split["query_pids"].to(torch.int64)
    g_pids_te = test_split["gallery_pids"].to(torch.int64)

    base_sim_te = compute_full_sim(q_m_te, g_m_te, q_a_te, g_a_te, aux_weight, device)
    base_m = rank_fast(base_sim_te, q_pids_te, g_pids_te, max_rank=10)
    if base_sim_te.shape[0] * base_sim_te.shape[1] <= 30_000_000:
        ref_cmc, ref_map, ref_inp, _ = reference_rank(
            base_sim_te.detach().cpu(), q_pids_te, g_pids_te, max_rank=10, get_mAP=True
        )
        max_diff = max(
            abs(base_m[0] - float(ref_cmc[0].item())),
            abs(base_m[1] - float(ref_cmc[4].item())),
            abs(base_m[2] - float(ref_cmc[9].item())),
            abs(base_m[3] - float(ref_map.item())),
            abs(base_m[4] - float(ref_inp.item())),
        )
        assert max_diff < 1e-3, f"rank_fast mismatch: {max_diff}"

    print(f"Base: R@1={base_m[0]:.3f} R@5={base_m[1]:.3f} R@10={base_m[2]:.3f} mAP={base_m[3]:.3f} mINP={base_m[4]:.3f}")

    if train_split is not None:
        qb_q_main = train_split["query_feats"]
        qb_q_aux = train_split.get("query_aux") if has_aux else None
    elif args.qb_bank_file:
        qb_bundle = _torch_load_cpu_or_dev(Path(args.qb_bank_file), "cpu")
        qb_tr = qb_bundle["train"]
        qb_q_main = qb_tr["query_feats"]
        qb_q_aux = qb_tr.get("query_aux") if (has_aux and "query_aux" in qb_tr) else None
        del qb_bundle
        print(f"Loaded inductive QB-Norm query bank from {args.qb_bank_file} ({int(qb_q_main.shape[0])} queries)")
    else:
        raise ValueError("Test-only bundle has no train split; pass --qb_bank_file for EBGR QB-Norm.")

    qbnorm_te = compute_qbnorm_stats(
        q_bank_main=qb_q_main, g_main=g_m_te, device=device,
        q_bank_aux=qb_q_aux,
        g_aux=g_a_te, aux_weight=aux_weight, qb_topk=args.qb_topk,
        exclude_same_pid=False, max_bank=args.max_qb_bank, seed=args.seed,
    )
    del qb_q_main, qb_q_aux
    graph_te = compute_reciprocal_gallery_graph(
        g_main=g_m_te, device=device, g_aux=g_a_te, aux_weight=aux_weight, k1=args.k_recip,
    )
    te_rel = build_split_relational_cache(
        q_m_te, g_m_te, q_a_te, g_a_te, q_pids_te, g_pids_te,
        aux_weight, k, qbnorm_te, graph_te, device,
        is_train=False, use_qbnorm_candidates=False, tau=args.temperature,
    )
    full_vals, _ = base_sim_te.topk(k + 1, dim=1, largest=True, sorted=True)
    outside_max_te = full_vals[:, k : k + 1].float()
    del qbnorm_te, graph_te

    exact_ranker = TopKExactRanker(
        base_sim_te, te_rel["topk_ids"], te_rel["base_topk"], outside_max_te,
        q_pids_te, g_pids_te, max_rank=10,
    )
    fast_m = exact_ranker.eval_topk(te_rel["base_topk"])
    exact_diff = max(abs(fast_m[i] - exact_ranker.scattered_base_metrics[i]) for i in range(5))
    assert exact_diff < 1e-3, f"TopKExactRanker internal exactness mismatch: {exact_diff} (fast={fast_m}, scattered={exact_ranker.scattered_base_metrics})"
    tk_diff = max(abs(fast_m[i] - base_m[i]) for i in range(5))
    assert tk_diff < 0.5, f"TopKExactRanker mismatch vs rank_fast: {tk_diff} (fast={fast_m}, base={base_m})"
    print(
        f"TopKExactRanker verified (internal_diff={exact_diff:.6f}, vs_rank_fast={tk_diff:.6f})"
    )

    del base_sim_te, full_vals, outside_max_te
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    test_cache = {
        "topk_ids": te_rel["topk_ids"],
        "base_topk": te_rel["base_topk"],
        "s_main_tk": te_rel["s_main_tk"],
        "node_feats": te_rel["node_feats"],
        "edge_feats": te_rel["edge_feats"],
        "q_main": q_m_te,
        "g_main": g_m_te,
        "q_pids": q_pids_te,
        "g_pids": g_pids_te,
        "base_metrics": base_m,
    }

    if args.eval_only:
        gc_r1 = Path(args.old_gc_ckpt)
        gc_map = gc_r1.parent / "best_map.pth"
        gc_sw = gc_r1.parent / "best_sweep.pth"
        old_summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, old_params, old_ms = load_external_old_gc(
            args, baseline, ds_tag, group_dir / "old_gc", test_cache, exact_ranker, alphas, device,
            r1_ckpt=gc_r1,
            map_ckpt=gc_map if gc_map.is_file() else None,
            sweep_ckpt=gc_sw if gc_sw.is_file() else None,
        )
        ep_caches = None
    else:
        ep_caches = build_epoch_caches(train_split, aux_weight, k, args, device)
        ext_r1, ext_map = _resolve_external_old_gc_ckpts(args.old_gc_ckpt_dir, baseline, ds_name)
        if ext_r1 is not None:
            old_summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, old_params, old_ms = load_external_old_gc(
                args, baseline, ds_tag, group_dir / "old_gc", test_cache, exact_ranker, alphas, device,
                r1_ckpt=ext_r1, map_ckpt=ext_map,
            )
        else:
            old_summary, s_old_test_a02, s_old_test_map, s_old_test_sweep, old_params, old_ms = train_old_gc_full(
                args, baseline, ds_tag, group_dir / "old_gc", train_split, ep_caches, test_cache, exact_ranker, alphas, device
            )

    by_loss: Dict[str, Dict] = {}
    for loss_mode in args.losses:
        loss_out: Dict[str, Dict] = {}
        if args.eval_only:
            b2_r1 = Path(args.b2_ckpt)
            b2_map = b2_r1.parent / "best_map.pth"
            b2_sw = b2_r1.parent / "best_sweep.pth"
            b2_summary, s_b2_test_a0, s_b2_test_map, s_b2_test_sweep, b2_params, b2_ms = load_external_rel_model(
                "b2", loss_mode, args, baseline, ds_tag, group_dir / f"b2_{loss_mode}",
                test_cache, exact_ranker, alphas, device,
                r1_ckpt=b2_r1,
                map_ckpt=b2_map if b2_map.is_file() else None,
                sweep_ckpt=b2_sw if b2_sw.is_file() else None,
            )
        else:
            assert ep_caches is not None and train_split is not None
            b2_summary, s_b2_test_a0, s_b2_test_map, s_b2_test_sweep, b2_params, b2_ms = train_rel_model(
                "b2", loss_mode, args, baseline, ds_tag, group_dir / f"b2_{loss_mode}",
                train_split, ep_caches, test_cache, exact_ranker, alphas, device,
            )
        loss_out["b2"] = b2_summary

        ens_dir = group_dir / f"ensemble_parallel_{loss_mode}"
        ens_dir.mkdir(parents=True, exist_ok=True)
        total_params = old_params + b2_params
        total_ms = old_ms + b2_ms

        r1_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_test_a02, s_b2_test_a0,
            base_m, params=total_params, ms_per_q=total_ms, step=0.1,
        )
        map_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_test_map, s_b2_test_map,
            base_m, params=total_params, ms_per_q=total_ms, step=0.1,
        )
        sweep_pair = evaluate_ensemble_scores(
            exact_ranker, test_cache["base_topk"], s_old_test_sweep, s_b2_test_sweep,
            base_m, params=total_params, ms_per_q=total_ms, step=0.1,
        )

        ens_summary: Dict = {
            "method": "ensemble_parallel",
            "loss_mode": loss_mode,
            "params": total_params,
            "ms_per_q": total_ms,
            "r1_pair": r1_pair,
            "map_pair": map_pair,
            "sweep_pair": sweep_pair,
        }

        formatted_log = format_hcr_log_text(
            baseline=baseline,
            ds_name=ds_tag,
            loss_mode=loss_mode,
            base_m=base_m,
            old_summary=old_summary,
            b2_summary=b2_summary,
            ens_summary=ens_summary,
        )
        (ens_dir / "train_log.txt").write_text(formatted_log, encoding="utf-8")
        flat_log_dir = Path(args.output_dir) / "formatted_logs"
        flat_log_dir.mkdir(parents=True, exist_ok=True)
        flat_log_path = flat_log_dir / f"{run_key}_{loss_mode}_hcr_log.txt"
        flat_log_path.write_text(formatted_log, encoding="utf-8")

        (ens_dir / "summary.json").write_text(json.dumps(ens_summary, indent=2), encoding="utf-8")
        loss_out["ensemble_parallel"] = ens_summary

        b50 = sweep_pair["blend_50_50"]
        fx = sweep_pair["fixed_3way"]
        oc = sweep_pair["oracle_3m"]
        mp = map_pair["oracle_3m"]
        print(
            f"\n--- [HCR-Rerank/{loss_mode} | sweep_pair] {run_key} | "
            f"50/50: R1={b50['R1']:.3f}({b50['dR1']:+.2f}) | "
            f"2/4/4: R1={fx['R1']:.3f}({fx['dR1']:+.2f}) R5@R1={fx['R5_at_R1']:.3f}({fx['dR5_at_R1']:+.2f}) | "
            f"oracle{oc['w_r1']}: R1={oc['R1']:.3f}({oc['dR1']:+.2f}) | "
            f"map_pair oracle{mp['w_map']}: mAP={mp['mAP']:.3f}({mp['dmAP']:+.2f}) ---"
        )
        print(f"  Saved formatted 66-row ASCII log -> {flat_log_path}")

        by_loss[loss_mode] = loss_out

    combo_summary: Dict = {
        "architecture": "HCR-Rerank",
        "baseline": baseline,
        "dataset": ds_name,
        "source_dataset": source_dataset,
        "ds_tag": ds_tag,
        "run_key": run_key,
        "eval_only": bool(args.eval_only),
        "methods": ["old_gc", "b2", "ensemble_parallel"],
        "base": {"R1": base_m[0], "R5": base_m[1], "R10": base_m[2], "mAP": base_m[3], "mINP": base_m[4]},
        "old_gc": old_summary,
        "losses": by_loss,
    }
    summary_path.write_text(json.dumps(combo_summary, indent=2), encoding="utf-8")
    print(f"\nSaved unified summary -> {summary_path}")


main = run_hcr


if __name__ == "__main__":
    run_hcr()
